# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""ROS image conversion, H.264 decoding and per-viewer lifecycle checks."""

import array
import asyncio
import os
import unittest
from unittest.mock import Mock, patch

from aiohttp import web, WSMsgType, WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
import av
import cv2
from cv_bridge import CvBridge
import numpy as np
from orchestrator.web_preview.encoder import CLOCK, Encoder, FPS, preview_size, TARGET_KBPS
from orchestrator.web_preview.server import create_app, PreviewTrack, resolve_topic
from sensor_msgs.msg import CompressedImage, Image


class PreviewTests(unittest.TestCase):

    def test_dimensions(self):
        for size, expected in [
                ((1280, 720), (640, 360)), ((640, 480), (640, 480)),
                ((424, 240), (424, 240)), ((480, 800), (480, 800)),
                ((800, 600), (640, 480)), ((641, 479), (640, 478))]:
            self.assertEqual(preview_size(*size), expected)
        with self.assertRaises(ValueError):
            preview_size(0, 480)

    def test_round_trip(self):
        encoder = Encoder()
        decoder = av.CodecContext.create('h264', 'r')
        for index, (width, height, ext) in enumerate([
                (1280, 720, '.jpg'), (640, 480, '.jpg'), (320, 240, '.jpg'),
                (641, 479, '.png'), (800, 600, None), (424, 240, None),
                (1920, 1080, '.jpg'), (672, 376, '.jpg'), (638, 358, '.jpg'),
                (1024, 768, '.jpg'), (640, 358, '.jpg')]):
            image = np.zeros((height, width, 3), dtype=np.uint8)
            for y in (0, height - 40):
                for x in (0, width - 40):
                    image[y:y + 40, x:x + 40] = 245
            if ext:
                data = array.array('B', cv2.imencode(ext, image)[1])
                msg = CompressedImage(data=data)
            else:
                msg = CvBridge().cv2_to_imgmsg(image, 'bgr8')
            original = bytes(msg.data)
            pts = index * CLOCK // FPS
            packet = encoder.encode(msg, pts)
            self.assertEqual(packet.pts, pts)
            self.assertTrue(packet.is_keyframe)
            frame, = decoder.decode(packet)
            self.assertEqual((frame.width, frame.height), preview_size(width, height))
            gray = frame.to_ndarray(format='gray')
            for corner in (gray[5, 5], gray[-5, 5], gray[5, -5], gray[-5, -5]):
                self.assertGreater(corner, 220)
            self.assertLess(gray[frame.height // 2, frame.width // 2], 16)
            self.assertEqual(bytes(msg.data), original)

    def test_scaled_jpeg_preserves_chroma(self):
        # Gray corner markers alone cannot detect corrupt chroma in a half-scale
        # 4:2:0 JPEG decode. Exercise saturated colors and spatial variation.
        y, x = np.indices((720, 1280), dtype=np.uint16)
        bgr = np.stack((x // 6, y // 3, (x + y) // 8), axis=-1).astype(np.uint8)
        bgr[80:240, 160:480] = (20, 30, 220)
        bgr[480:640, 800:1120] = (220, 30, 20)
        jpeg = cv2.imencode('.jpg', bgr)[1]
        reference = cv2.resize(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), (640, 360),
                               interpolation=cv2.INTER_AREA)
        msg = CompressedImage(data=array.array('B', jpeg))
        packet = Encoder().encode(msg, 0)
        frame, = av.CodecContext.create('h264', 'r').decode(packet)
        self.assertEqual(frame.color_range, 2)
        output = frame.to_ndarray(format='bgr24')
        self.assertGreater(cv2.PSNR(reference, output), 32)

    def test_late_join_resets_decoder(self):
        encoder = Encoder()
        pixels = np.zeros((240, 320, 3), dtype=np.uint8)
        msg = CvBridge().cv2_to_imgmsg(pixels, 'bgr8')
        encoder.encode(msg, 0)
        self.assertEqual(TARGET_KBPS, 1000)
        self.assertEqual(encoder.codec.bit_rate, 1_000_000)
        self.assertEqual(encoder.codec.name, 'libx264')
        self.assertFalse(encoder.encode(msg, CLOCK // FPS).is_keyframe)
        packet = encoder.encode(msg, 2 * CLOCK // FPS, keyframe=True)
        self.assertTrue(packet.is_keyframe)
        self.assertEqual(len(av.CodecContext.create('h264', 'r').decode(packet)), 1)

    def test_topic_types(self):
        graph = {
            '/a': ['sensor_msgs/msg/Image'],
            '/b/custom': ['sensor_msgs/msg/CompressedImage'],
            '/c/compressed': ['sensor_msgs/msg/CompressedImage'],
            '/other': ['std_msgs/msg/String'],
        }
        self.assertEqual(resolve_topic(graph, '/a'), ('/a', Image))
        self.assertEqual(resolve_topic(graph, '/b/custom'), ('/b/custom', CompressedImage))
        self.assertEqual(resolve_topic(graph, '/c'), ('/c/compressed', CompressedImage))
        with self.assertRaises(web.HTTPNotFound):
            resolve_topic(graph, '/other')


class TrackTests(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.node = Mock()
        self.pool = {}
        cls = self.enterContext(patch('orchestrator.web_preview.server.Encoder'))
        self.encoder = cls.return_value
        self.clock = self.enterContext(patch('orchestrator.web_preview.server.monotonic'))
        self.encoder.encode.side_effect = lambda msg, pts, key: Mock(data=msg, is_keyframe=key)

    def track(self):
        track = PreviewTrack(self.pool, self.node, '/a', Image)
        self.addCleanup(track.stop)
        return track

    def publish(self, number, hz=FPS):
        self.clock.return_value = 1 + number / hz
        self.node.create_subscription.call_args.args[2](number)

    async def test_share_and_release(self):
        a, b = self.track(), self.track()
        self.node.create_subscription.assert_not_called()
        first = asyncio.create_task(a.recv())
        await asyncio.sleep(0)
        self.publish(0)
        self.assertEqual((await asyncio.wait_for(first, 1)).data, 0)
        second = asyncio.create_task(b.recv())
        await asyncio.sleep(0)
        self.publish(1)
        shared = await asyncio.wait_for(second, 1)
        self.assertTrue(shared.is_keyframe)
        self.assertIs(await asyncio.wait_for(a.recv(), 1), shared)
        self.assertEqual(self.encoder.encode.call_count, 2)
        self.node.create_subscription.assert_called_once()
        a.stop()
        self.node.destroy_subscription.assert_not_called()
        self.publish(2)
        self.assertEqual((await asyncio.wait_for(b.recv(), 1)).data, 2)
        b.stop()
        b.stop()
        self.node.destroy_subscription.assert_called_once()
        self.assertFalse(self.pool)

    async def test_limit_and_coalesce(self):
        track = self.track()
        task = asyncio.create_task(track.recv())
        await asyncio.sleep(0)
        for index in range(10):
            self.publish(index, 30)
        self.assertEqual((await asyncio.wait_for(task, 1)).data, 8)
        self.encoder.encode.assert_called_once()
        blocked = asyncio.create_task(track.recv())
        await asyncio.sleep(0)
        track.stop()
        with self.assertRaises(MediaStreamError):
            await asyncio.wait_for(blocked, 1)

    async def test_slow_viewer_waits_for_keyframe(self):
        a, b = self.track(), self.track()
        first = asyncio.gather(a.recv(), b.recv())
        await asyncio.sleep(0)
        self.publish(0)
        await asyncio.wait_for(first, 1)
        for index in range(1, 4):
            self.publish(index)
            self.assertEqual((await asyncio.wait_for(a.recv(), 1)).data, index)
        self.assertFalse(b.ready.is_set())
        self.assertIsNone(b.packet)
        key = Mock(is_keyframe=True)
        b.deliver(key)
        self.assertIs(await asyncio.wait_for(b.recv(), 1), key)


class SignalingTests(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):
        self.node = Mock()
        self.node.get_topic_names_and_types.return_value = [
            ('/a', ['sensor_msgs/msg/Image']), ('/other', ['std_msgs/msg/String'])]
        self.client = TestClient(TestServer(create_app(self.node)))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()
        self.headers = {'Origin': str(self.client.make_url('/')).rstrip('/')}

    async def make_offer(self, kind='video', receiver=None):
        if receiver is None:
            receiver = RTCPeerConnection(RTCConfiguration(iceServers=[]))
            self.addAsyncCleanup(receiver.close)
        receiver.addTransceiver(kind, direction='recvonly')
        await receiver.setLocalDescription(await receiver.createOffer())
        return {'topic': '/a', 'sdp': receiver.localDescription.sdp, 'type': 'offer'}

    async def open_socket(self):
        socket = await self.client.ws_connect('/offer', headers=self.headers)
        self.addAsyncCleanup(socket.close)
        return socket

    async def test_standalone_ui_direct_signaling(self):
        offer = await self.make_offer()
        for origin in ('http://localhost:3000', 'http://127.0.0.1:5173', 'http://[::1]:5173',
                       'http://192.168.1.20:3000'):
            headers = {'Origin': origin, 'X-Real-IP': '192.168.1.20'}
            async with self.client.ws_connect('/offer', headers=headers) as ws:
                await ws.send_json(offer)
                self.assertEqual((await ws.receive_json())['type'], 'answer')
            response = await self.client.post('/offer', json=offer, headers=headers)
            self.assertEqual(response.status, 403)

    async def test_standalone_ui_rejects_unrelated_or_missing_origins(self):
        for origin in (None, 'null', 'http://192.168.1.21:3000', 'https://localhost.example.org',
                       'http://other@localhost', 'http://localhost:65536', 'file://localhost',
                       'http://localhost:3000/path', 'http://[::1'):
            headers = {'X-Real-IP': '192.168.1.20'}
            if origin is not None:
                headers['Origin'] = origin
            with self.assertRaises(WSServerHandshakeError) as failure:
                await self.client.ws_connect('/offer', headers=headers)
            self.assertEqual(failure.exception.status, 403)
        self.node.create_subscription.assert_not_called()

    async def test_additional_preview_origins_are_exact(self):
        with patch.dict(os.environ, CYCLO_WEB_PREVIEW_ORIGINS='https://ui.example.org, http://lab:3000'):
            client = TestClient(TestServer(create_app(self.node)))
        self.addAsyncCleanup(client.close)
        await client.start_server()
        for origin in ('https://ui.example.org', 'http://lab:3000'):
            async with client.ws_connect('/offer', headers={'Origin': origin}) as ws:
                await ws.send_json(await self.make_offer())
                self.assertEqual((await ws.receive_json())['type'], 'answer')
        for origin in ('http://lab:3001', 'http://ui.example.org', 'https://ui.example.org.other'):
            with self.assertRaises(WSServerHandshakeError) as failure:
                await client.ws_connect('/offer', headers={'Origin': origin})
            self.assertEqual(failure.exception.status, 403)

    async def test_socket_validates_origin_and_offer(self):
        with self.assertRaises(WSServerHandshakeError) as failure:
            await self.client.ws_connect('/offer', headers={'Origin': 'http://other'})
        self.assertEqual(failure.exception.status, 403)
        for data in ({}, await self.make_offer('audio'),
                     dict(await self.make_offer(), topic='/other')):
            socket = await self.open_socket()
            await socket.send_json(data)
            self.assertEqual((await socket.receive()).type, WSMsgType.CLOSE)
        self.node.create_subscription.assert_not_called()

    async def test_closed_or_invalid_socket_does_not_keep_the_last_slot(self):
        with patch('orchestrator.web_preview.server.MAX_PEERS', 1):
            unused = await self.open_socket()
            await unused.close()
            invalid = await self.open_socket()
            await invalid.send_str('not JSON')
            self.assertEqual((await invalid.receive()).type, WSMsgType.CLOSE)
            replacement = await self.open_socket()
            await replacement.send_json(await self.make_offer())
            self.assertEqual((await replacement.receive_json())['type'], 'answer')
        self.node.create_subscription.assert_not_called()

    async def test_heartbeat_does_not_extend_the_offer_deadline(self):
        with patch('orchestrator.web_preview.server.OFFER_TIMEOUT', 0.2):
            socket = await self.open_socket()

            async def keep_alive():
                while not socket.closed:
                    await socket.pong()
                    await asyncio.sleep(0.03)

            task = asyncio.create_task(keep_alive())
            try:
                message = await asyncio.wait_for(socket.receive(), 1)
                self.assertEqual((message.type, message.data), (WSMsgType.CLOSE, 1008))
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.node.create_subscription.assert_not_called()

    async def test_socket_departure_cancels_pending_ice_and_releases_capacity(self):
        offer = await self.make_offer()
        entered = asyncio.Event()
        cancelled = asyncio.Event()

        async def resolving(*args):
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        with patch('orchestrator.web_preview.server.MAX_PEERS', 1):
            with patch.object(RTCPeerConnection, 'setRemoteDescription', resolving):
                socket = await self.open_socket()
                await socket.send_json(offer)
                await asyncio.wait_for(entered.wait(), 1)
                busy = await self.client.post('/offer', json=offer, headers=self.headers)
                self.assertEqual(busy.status, 503)
                await socket.close()
                await asyncio.wait_for(cancelled.wait(), 1)
            replacement = await self.open_socket()
            await replacement.send_json(offer)
            self.assertEqual((await replacement.receive_json())['type'], 'answer')
            with self.assertRaises(WSServerHandshakeError) as failure:
                await self.open_socket()
            self.assertEqual(failure.exception.status, 503)
        self.node.create_subscription.assert_not_called()

    async def test_closed_transport_does_not_hold_onto_the_peer(self):
        offer = await self.make_offer()
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(peer.close)
        with patch('orchestrator.web_preview.server.RTCPeerConnection', return_value=peer):
            socket = await self.open_socket()
            await socket.send_json(offer)
            self.assertEqual((await socket.receive_json())['type'], 'answer')
            sender, = peer.getSenders()
            await socket.close()
        self.assertEqual(peer.connectionState, 'closed')
        self.assertFalse(sender.transport.listeners('statechange'))

    async def test_closing_signaling_releases_only_its_own_live_track(self):
        subscribed = asyncio.Event()
        released = asyncio.Event()
        self.node.create_subscription.side_effect = lambda *args: subscribed.set()
        self.node.destroy_subscription.side_effect = lambda *args: released.set()

        async def join():
            receiver = RTCPeerConnection(RTCConfiguration(iceServers=[]))
            self.addAsyncCleanup(receiver.close)
            connected = asyncio.Event()

            @receiver.on('connectionstatechange')
            def state_changed():
                if receiver.connectionState == 'connected':
                    connected.set()

            socket = await self.open_socket()
            await socket.send_json(await self.make_offer(receiver=receiver))
            reply = await socket.receive_json()
            await receiver.setRemoteDescription(RTCSessionDescription(**reply))
            await asyncio.wait_for(connected.wait(), 3)
            return socket

        with patch('orchestrator.web_preview.server.MAX_PEERS', 2):
            first = await join()
            await asyncio.wait_for(subscribed.wait(), 1)
            second = await join()
            await first.close()
            third = await join()
            self.node.create_subscription.assert_called_once()
            await second.close()
            self.assertFalse(released.is_set())
            await third.close()
            await asyncio.wait_for(released.wait(), 1)
            self.node.destroy_subscription.assert_called_once()

    async def test_same_origin_video_only(self):
        post = self.client.post
        request = await self.make_offer()
        response = await post('/offer', json=request, headers={'Origin': 'http://other'})
        self.assertEqual(response.status, 403)
        response = await post('/offer', data='invalid', headers=self.headers)
        self.assertEqual(response.status, 415)
        for invalid in (await self.make_offer('audio'), dict(request, sdp='invalid'), {}):
            response = await post('/offer', json=invalid, headers=self.headers)
            self.assertEqual(response.status, 400)
        for topic in ('/other', '/missing'):
            response = await post('/offer', json=dict(request, topic=topic), headers=self.headers)
            self.assertEqual(response.status, 404)
        self.node.create_subscription.assert_not_called()

    async def test_h264_only_and_no_subscription_before_connect(self):
        request = await self.make_offer()
        with patch('orchestrator.web_preview.server.MAX_PEERS', 1):
            response = await self.client.post('/offer', json=request, headers=self.headers)
            self.assertEqual(response.status, 200)
            answer = await response.json()
            self.assertEqual(answer['type'], 'answer')
            self.assertIn('a=sendonly', answer['sdp'])
            codecs = [line.split()[1] for line in answer['sdp'].splitlines()
                      if line.startswith('a=rtpmap:')]
            self.assertEqual(codecs, ['H264/90000'])
            busy = await self.client.post('/offer', json=request, headers=self.headers)
            self.assertEqual(busy.status, 503)
        self.node.create_subscription.assert_not_called()


if __name__ == '__main__':
    unittest.main()
