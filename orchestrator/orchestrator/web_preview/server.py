# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Serve one shared H.264 encoder per active ROS image topic."""

import asyncio
from ipaddress import ip_address
import os
import threading
from time import monotonic
from urllib.parse import urlsplit

from aiohttp import web, WSMsgType
from aiortc import MediaStreamTrack, RTCConfiguration, RTCPeerConnection, RTCRtpSender
from aiortc import RTCSessionDescription
from aiortc.exceptions import OperationError
from aiortc.mediastreams import MediaStreamError
from aiortc.sdp import SessionDescription
import cv2
from cv_bridge import CvBridgeError
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CompressedImage, Image

from .encoder import CLOCK, Encoder, FPS

MAX_PEERS = 16
MAX_SIGNAL_BYTES = 64 * 1024
OFFER_TIMEOUT = 5


def resolve_topic(graph, topic):
    if not isinstance(topic, str) or not topic.startswith('/'):
        raise web.HTTPBadRequest()
    for name in (topic, topic + '/compressed'):
        if 'sensor_msgs/msg/CompressedImage' in graph.get(name, ()):
            return name, CompressedImage
    if 'sensor_msgs/msg/Image' in graph.get(topic, ()):
        return topic, Image
    raise web.HTTPNotFound()


class Camera:
    """One ROS subscription and one serial encoder per active source."""

    def __init__(self, node, topic, msg_type):
        self.node = node
        self.encoder = Encoder()
        self.loop = asyncio.get_running_loop()
        self.tracks = set()
        self.keyframe = False
        self.ready = asyncio.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.next_frame = 0
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.subscription = node.create_subscription(msg_type, topic, self._receive, qos)
        self.task = self.loop.create_task(self._pump())

    def _receive(self, msg):
        # Advance a fixed schedule on the ROS thread. Allow camera jitter and
        # reset after a pause, without delaying a fresh 15 Hz frame on a timer.
        now = monotonic()
        if now + 1 / (3 * FPS) < self.next_frame:
            return
        if now > self.next_frame + 0.5 / FPS:
            self.next_frame = now
        self.next_frame += 1 / FPS
        with self.lock:
            notify = self.latest is None
            self.latest = (msg, round(now * CLOCK))
        if notify:
            self.loop.call_soon_threadsafe(self.ready.set)

    async def _pump(self):
        try:
            while self.tracks:
                await self.ready.wait()
                self.ready.clear()
                with self.lock:
                    msg, pts = self.latest
                    self.latest = None
                keyframe, self.keyframe = self.keyframe, False
                try:
                    packet = await asyncio.to_thread(self.encoder.encode, msg, pts, keyframe)
                except (CvBridgeError, cv2.error, ValueError, OSError) as exc:
                    self.keyframe = True
                    self.node.get_logger().warning(
                        f'Preview frame skipped: {exc}', throttle_duration_sec=5)
                    continue
                # aiortc reads the same Annex B packet for each independent RTP session.
                for track in self.tracks:
                    track.deliver(packet)
        except Exception as exc:
            self.node.get_logger().error(f'Preview encoder stopped: {exc}')
            for track in list(self.tracks):
                track.stop()

    def close(self):
        self.node.destroy_subscription(self.subscription)
        self.task.cancel()


class PreviewTrack(MediaStreamTrack):
    """Per-viewer delivery slot. Slow peers never block the encoder."""

    kind = 'video'

    def __init__(self, cameras, node, topic, msg_type):
        super().__init__()
        self.cameras = cameras
        self.node = node
        self.source = (topic, msg_type)
        self.camera = None
        self.ready = asyncio.Event()
        self.packet = None
        self.needs_keyframe = True

    def deliver(self, packet):
        # A missing predicted frame invalidates the following reference chain.
        # Drop the stale slot and resume this peer at the next independent frame.
        if self.packet is not None:
            self.packet = None
            self.ready.clear()
            self.needs_keyframe = True
        if self.needs_keyframe and not packet.is_keyframe:
            return
        self.needs_keyframe = False
        self.packet = packet
        self.ready.set()

    async def recv(self):
        if self.readyState != 'live':
            raise MediaStreamError
        if self.camera is None:
            # Defer ROS and encoder work until ICE and DTLS have succeeded.
            camera = self.cameras.get(self.source)
            if camera is None:
                camera = Camera(self.node, *self.source)
                self.cameras[self.source] = camera
            self.camera = camera
            camera.keyframe = True
            camera.tracks.add(self)
        while self.readyState == 'live':
            await self.ready.wait()
            self.ready.clear()
            if self.packet is not None:
                packet, self.packet = self.packet, None
                return packet
        raise MediaStreamError

    def stop(self):
        if self.readyState == 'live':
            if self.camera is not None:
                self.camera.tracks.remove(self)
                if not self.camera.tracks:
                    self.cameras.pop(self.source)
                    self.camera.close()
                self.camera = None
            self.packet = None
            self.ready.set()
            super().stop()


def _validate_offer(data):
    if not isinstance(data, dict) or data.get('type') != 'offer':
        raise web.HTTPBadRequest()
    sdp = data.get('sdp')
    if not isinstance(sdp, str):
        raise web.HTTPBadRequest()
    try:
        media = SessionDescription.parse(sdp).media
    except (ValueError, AssertionError, KeyError, IndexError) as exc:
        raise web.HTTPBadRequest() from exc
    if len(media) != 1 or media[0].kind != 'video' or media[0].direction != 'recvonly':
        raise web.HTTPBadRequest()
    return sdp


def _check_origin(request, external_origins=None):
    origins = request.headers.getall('Origin', [])
    if len(origins) != 1:
        raise web.HTTPForbidden()
    origin, = origins
    if origin in (f'http://{request.host}', f'https://{request.host}'):
        return
    # Only the receive-only WebSocket supports standalone browser UIs.
    if external_origins is None:
        raise web.HTTPForbidden()
    try:
        url = urlsplit(origin)
        if (url.scheme not in ('http', 'https') or not url.hostname
                or url.username is not None or url.port == 0
                or origin != f'{url.scheme}://{url.netloc}'):
            raise web.HTTPForbidden()
        if origin in external_origins or url.hostname in ('localhost', '127.0.0.1', '::1'):
            return
        # The built-in proxy overwrites X-Real-IP. Never trust a forwarded
        # address from a direct, non-loopback connection.
        client = ip_address(request.remote)
        if client.is_loopback:
            client = ip_address(request.headers.get('X-Real-IP', request.remote))
        if client.is_private and ip_address(url.hostname) == client:
            return
    except ValueError:
        pass
    raise web.HTTPForbidden()


async def _serve_socket(socket, reserve):
    # A receive timeout restarts on each pong. An idle browser must still
    # release its slot even when it responds to every heartbeat.
    async with asyncio.timeout(OFFER_TIMEOUT):
        message = await socket.receive()
    if message.type != WSMsgType.TEXT:
        return
    answer, close = reserve(message.json(), socket)

    # The client sends exactly one offer. Watch for departure even while
    # setRemoteDescription is still resolving ICE candidates.
    departed = asyncio.create_task(socket.receive())
    pending = asyncio.create_task(answer())
    try:
        done, _ = await asyncio.wait((departed, pending), return_when=asyncio.FIRST_COMPLETED)
        if departed not in done:
            await socket.send_json(pending.result())
            await departed
    finally:
        pending.cancel()
        departed.cancel()
        await asyncio.gather(pending, departed, return_exceptions=True)
        await close()


def create_app(node):
    external_origins = {
        v.strip() for v in os.getenv('CYCLO_WEB_PREVIEW_ORIGINS', '').split(',') if v.strip()
    }
    peers = {}
    sockets = set()
    cameras = {}
    codecs = [
        c for c in RTCRtpSender.getCapabilities('video').codecs
        if c.mimeType == 'video/H264' and c.parameters.get('profile-level-id') == '42e01f'
    ]
    if not codecs:
        raise RuntimeError('H.264 constrained baseline is unavailable')

    def reserve(data, socket=None):
        # Both signaling paths share the cap. No await between check and reservation.
        if len(peers) >= MAX_PEERS:
            raise web.HTTPServiceUnavailable()
        sdp = _validate_offer(data)
        source = resolve_topic(dict(node.get_topic_names_and_types()), data.get('topic'))
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        track = PreviewTrack(cameras, node, *source)

        async def close():
            if pc in peers:
                del peers[pc]
                sockets.discard(socket)
                timeout.cancel()
                track.stop()
                await pc.close()
                # aiortc leaves a bound callback on the stopped DTLS transport.
                # Release the closed peer and its stream state immediately.
                for sender in pc.getSenders():
                    sender.transport.remove_all_listeners('statechange')
                if socket is not None:
                    await socket.close()

        peers[pc] = close
        # Expire abandoned SDP exchanges even if ICE never reports a failure.
        timeout = asyncio.get_running_loop().call_later(12, lambda: asyncio.create_task(close()))

        @pc.on('connectionstatechange')
        async def state_change():
            if pc.connectionState == 'connected':
                timeout.cancel()
            elif pc.connectionState in ('failed', 'closed'):
                await close()

        async def answer():
            async with asyncio.timeout(8):
                transceiver = pc.addTransceiver(track, direction='sendonly')
                transceiver.setCodecPreferences(codecs)
                await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type='offer'))
                await pc.setLocalDescription(await pc.createAnswer())
                reply = pc.localDescription
                return {'sdp': reply.sdp, 'type': reply.type}

        return answer, close

    async def preview(request):
        _check_origin(request, external_origins)
        if len(sockets) >= MAX_PEERS or len(peers) >= MAX_PEERS:
            raise web.HTTPServiceUnavailable()
        # The socket owns just this tile, including before ICE connects.
        # Ping/pong bounds cleanup if a network outage hides the TCP close.
        # Return the slot before acknowledging the close handshake.
        socket = web.WebSocketResponse(
            autoclose=False, heartbeat=4, timeout=1, max_msg_size=MAX_SIGNAL_BYTES, compress=False)
        sockets.add(socket)
        try:
            await socket.prepare(request)
            try:
                await _serve_socket(socket, reserve)
            except (ValueError, OperationError, web.HTTPException, TimeoutError):
                await socket.close(code=1008)
            except ConnectionError:
                pass
            return socket
        finally:
            sockets.discard(socket)

    async def offer(request):
        # Keep the previous POST contract for clients using an older UI build.
        _check_origin(request)
        if request.content_type != 'application/json':
            raise web.HTTPUnsupportedMediaType()
        try:
            data = await request.json()
        except ValueError as exc:
            raise web.HTTPBadRequest() from exc
        answer, close = reserve(data)
        try:
            return web.json_response(await answer())
        except (ValueError, OperationError) as exc:
            await close()
            raise web.HTTPBadRequest() from exc
        except BaseException:
            await close()
            raise

    async def shutdown(app):
        await asyncio.gather(*(close() for close in list(peers.values())))
        await asyncio.gather(*(socket.close() for socket in list(sockets) if socket.prepared))

    app = web.Application(client_max_size=MAX_SIGNAL_BYTES)
    app.router.add_get('/offer', preview, allow_head=False)
    app.router.add_post('/offer', offer)
    app.on_shutdown.append(shutdown)
    return app


def main():
    cv2.setNumThreads(1)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('web_preview')
    port = node.declare_parameter('port', 7085).value
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin)
    thread.start()
    try:
        web.run_app(create_app(node), host='127.0.0.1', port=port, access_log=None)
    finally:
        executor.shutdown()
        thread.join()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
