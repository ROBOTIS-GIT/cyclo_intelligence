// Copyright 2026 ROBOTIS CO., LTD.
// SPDX-License-Identifier: Apache-2.0

const START_TIMEOUT = 8000;
// Allow two keyframe intervals before declaring a live tile stalled.
const FRAME_TIMEOUT = 2000;

function previewEndpoint(robotUrl) {
  const url = new URL(robotUrl);
  if (!['http:', 'https:', 'ws:', 'wss:'].includes(url.protocol)
      || url.username || url.password || url.search || url.hash
      || !['/', '/webrtc/offer'].includes(url.pathname)) {
    throw new TypeError('Expected a Cyclo UI origin or WebSocket offer URL');
  }
  url.protocol = ['https:', 'wss:'].includes(url.protocol) ? 'wss:' : 'ws:';
  url.pathname = '/webrtc/offer';
  return url.href;
}

async function negotiate(peer, topic, signal, failed, endpoint) {
  peer.addTransceiver('video', { direction: 'recvonly' });
  const offer = await peer.createOffer();
  if (signal.aborted) return;
  await peer.setLocalDescription(offer);
  if (signal.aborted) return;
  // Send one offer with all local ICE candidates.
  if (peer.iceGatheringState !== 'complete') {
    await new Promise((resolve) => {
      peer.onicegatheringstatechange = () => {
        if (peer.iceGatheringState === 'complete') resolve();
      };
      signal.addEventListener('abort', resolve, { once: true });
    });
  }
  if (signal.aborted) return;
  // Keep signaling open for the lifetime of this tile. Closing the tab also
  // drops the socket when the browser skips React cleanup or pagehide.
  const socket = new WebSocket(endpoint);
  signal.addEventListener('abort', () => socket.close(), { once: true });
  socket.onerror = socket.onclose = failed;
  socket.onopen = () => {
    if (!signal.aborted) {
      socket.send(JSON.stringify({ topic, type: 'offer', sdp: peer.localDescription.sdp }));
    }
  };
  socket.onmessage = async ({ data }) => {
    if (signal.aborted) return;
    socket.onmessage = null;
    try {
      await peer.setRemoteDescription(JSON.parse(data));
    } catch {
      failed();
    }
  };
}

// One receive-only connection per visible tile. Retrying a stalled camera
// must never start a second encoder or change the streaming format.
// Standalone UIs can pass the robot's UI origin as the fourth argument.
export function startWebRtcPreview(video, topic, onStatus, robotUrl = window.location.origin) {
  const endpoint = previewEndpoint(robotUrl);
  const codecs = window.RTCRtpReceiver?.getCapabilities?.('video')?.codecs;
  if (!window.RTCPeerConnection || (codecs && !codecs.some(c => c.mimeType === 'video/H264'))) {
    onStatus('H.264 video is unavailable in this browser');
    return () => {};
  }
  let retry;
  let backoff = 1000;
  let disconnect;

  const connect = () => {
    const controller = new AbortController();
    const { signal } = controller;
    let peer;
    let deadline;
    let frameCallback;
    let lastFrame;
    const close = () => {
      if (signal.aborted) return;
      controller.abort();
      clearTimeout(deadline);
      if (frameCallback !== undefined) video.cancelVideoFrameCallback(frameCallback);
      video.onloadeddata = video.onerror = video.ontimeupdate = null;
      peer?.close();
      video.srcObject = null;
    };
    disconnect = close;
    const failed = () => {
      if (signal.aborted) return;
      close();
      onStatus('Reconnecting camera…');
      retry = setTimeout(connect, backoff);
      backoff = Math.min(8000, backoff * 2);
    };
    const checkFrames = () => {
      if (signal.aborted) return;
      const remaining = FRAME_TIMEOUT - (performance.now() - lastFrame);
      if (remaining <= 0) failed();
      else deadline = setTimeout(checkFrames, remaining);
    };
    const frame = () => {
      if (signal.aborted) return;
      lastFrame = performance.now();
      if (video.requestVideoFrameCallback) frameCallback = video.requestVideoFrameCallback(frame);
    };
    video.onerror = failed;
    video.onloadeddata = () => {
      if (signal.aborted) return;
      clearTimeout(deadline);
      video.onloadeddata = null;
      backoff = 1000;
      onStatus('');
      frame();
      if (!video.requestVideoFrameCallback) video.ontimeupdate = frame;
      deadline = setTimeout(checkFrames, FRAME_TIMEOUT);
    };
    deadline = setTimeout(failed, START_TIMEOUT);
    try {
      peer = new RTCPeerConnection({ iceServers: [] });
      peer.ontrack = ({ track }) => {
        if (signal.aborted) return;
        track.onended = failed;
        video.srcObject = new MediaStream([track]);
      };
      peer.onconnectionstatechange = () => {
        if (['failed', 'closed'].includes(peer.connectionState)) failed();
      };
      negotiate(peer, topic, signal, failed, endpoint).catch(failed);
    } catch {
      failed();
    }
  };

  connect();
  return () => {
    clearTimeout(retry);
    disconnect();
  };
}
