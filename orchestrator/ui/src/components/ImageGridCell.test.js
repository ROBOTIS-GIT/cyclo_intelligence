import { StrictMode } from 'react';
import { configureStore } from '@reduxjs/toolkit';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { Provider } from 'react-redux';
import ImageGridCell from './ImageGridCell';
import ImageGrid from './ImageGrid';
import { startWebRtcPreview } from './webrtcPreview';
import rosReducer from '../features/ros/rosSlice';
import { useRosServiceCaller } from '../hooks/useRosServiceCaller';
import { requestSupervisorApi } from '../features/missionCanvas/lib/btNodeApi';

jest.mock('../hooks/useRosServiceCaller', () => ({ useRosServiceCaller: jest.fn() }));
jest.mock('../features/missionCanvas/lib/btNodeApi', () => ({ requestSupervisorApi: jest.fn().mockResolvedValue({}) }));
jest.mock('react-hot-toast', () => ({ __esModule: true, default: { success: jest.fn(), error: jest.fn() } }));

const originalPeer = window.RTCPeerConnection;
const originalSocket = window.WebSocket;
let peers;
let sockets;
let offers;
let observers;
let originalResizeObserver;
beforeEach(() => {
  localStorage.clear();
  peers = [];
  sockets = [];
  window.WebSocket = class {
    constructor(url) { this.url = url; sockets.push(this); }
    send = jest.fn();
    close = jest.fn();
  };
  offers = jest.fn(() => new Promise(() => {}));
  window.RTCPeerConnection = class {
    constructor() { peers.push(this); }
    addTransceiver = jest.fn();
    createOffer = offers;
    setLocalDescription = jest.fn(async (offer) => { this.localDescription = offer; });
    iceGatheringState = 'complete';
    setRemoteDescription = jest.fn();
    close = jest.fn();
  };
  requestSupervisorApi.mockResolvedValue({});
  jest.useFakeTimers();
  observers = [];
  originalResizeObserver = global.ResizeObserver;
  global.ResizeObserver = class {
    constructor(callback) { this.callback = callback; observers.push(this); }
    observe(target) { this.target = target; }
    disconnect = jest.fn();
  };
});
afterEach(() => {
  window.RTCPeerConnection = originalPeer;
  window.WebSocket = originalSocket;
  jest.useRealTimers();
  global.ResizeObserver = originalResizeObserver;
});

const mountCell = (props = {}) => {
  const store = configureStore({ reducer: { ros: rosReducer } });
  const defaults = { topic: '/camera/image/compressed', idx: 0, onClose: jest.fn(), onPlusClick: jest.fn(), onRotateClick: jest.fn() };
  const element = (overrides = {}) => <Provider store={store}><StrictMode><ImageGridCell {...defaults} {...props} {...overrides} /></StrictMode></Provider>;
  const view = render(element());
  act(() => jest.advanceTimersByTime(500));
  return { ...view, store, defaults, update: (overrides) => view.rerender(element(overrides)) };
};

const resize = (width, height) => act(() => {
  observers.filter((observer) => !observer.disconnect.mock.calls.length).forEach((observer) => {
    observer.target.getBoundingClientRect = () => ({ width, height });
    observer.callback([{ contentRect: { width, height } }]);
  });
});
const loadImage = (img, width, height) => {
  Object.defineProperties(img, { videoWidth: { configurable: true, value: width }, videoHeight: { configurable: true, value: height } });
  fireEvent(img, new Event('resize'));
};

test('config label and resize controls do not reconnect the image stream', () => {
  const { update } = mountCell({ dragHandleProps: {}, resizeHandleProps: {} });
  const img = screen.getByLabelText(/^\//, { selector: 'video' });
  const peerCount = peers.length;
  update({ label: 'cam_left_head', style: { width: 350, height: 260 } });
  expect(screen.getByText('cam_left_head').title).toBe('/camera/image/compressed');
  expect(screen.queryByRole('button', { name: 'Move camera 1' })).not.toBeInTheDocument();
  expect(screen.getByRole('group', { name: 'Move camera 1' })).toHaveAttribute('tabindex', '0');
  expect(screen.getByRole('button', { name: 'Resize camera 1' })).toBeVisible();
  expect(screen.getByLabelText(/^\//, { selector: 'video' })).toBe(img);
  expect(peers).toHaveLength(peerCount);
});

test('image pointer events reorder without involving rotate, close or resize controls', () => {
  const onPointerDown = jest.fn();
  const resizePointerDown = jest.fn();
  const { defaults } = mountCell({
    dragHandleProps: { onPointerDown },
    resizeHandleProps: { onPointerDown: resizePointerDown },
  });
  const image = screen.getByLabelText(/^\//, { selector: 'video' });
  const peerCount = peers.length;
  expect(image.draggable).toBe(false);
  fireEvent.pointerDown(image, { button: 0 });
  expect(onPointerDown).toHaveBeenCalledTimes(1);
  fireEvent.pointerDown(screen.getByRole('button', { name: 'Rotate camera 1' }));
  fireEvent.click(screen.getByRole('button', { name: 'Rotate camera 1' }));
  fireEvent.pointerDown(screen.getByRole('button', { name: 'Resize camera 1' }));
  expect(onPointerDown).toHaveBeenCalledTimes(1);
  expect(resizePointerDown).toHaveBeenCalledTimes(1);
  expect(defaults.onRotateClick).toHaveBeenCalledWith(0);
  expect(peers).toHaveLength(peerCount);
  fireEvent.pointerDown(screen.getByRole('button', { name: 'Close camera 1' }));
  expect(onPointerDown).toHaveBeenCalledTimes(1);
});

test.each([0, 90, 180, 270])('contains the entire natural image at %i degrees without reconnecting on resize', (rotationDegrees) => {
  const { update } = mountCell({ rotationDegrees });
  const img = screen.getByLabelText(/^\//, { selector: 'video' });
  const peerCount = peers.length;
  resize(320, 180);
  loadImage(img, 640, 480);
  expect(img.style.objectFit).toBe('contain');
  const quarterTurn = rotationDegrees === 90 || rotationDegrees === 270;
  expect(parseFloat(img.style.width)).toBeCloseTo(quarterTurn ? 180 : 240);
  expect(parseFloat(img.style.height)).toBeCloseTo(quarterTurn ? 135 : 180);
  resize(180, 320);
  expect(parseFloat(img.style.width)).toBeCloseTo(quarterTurn ? 240 : 180);
  expect(parseFloat(img.style.height)).toBeCloseTo(quarterTurn ? 180 : 135);
  update({ style: { width: '180px' } });
  expect(screen.getByLabelText(/^\//, { selector: 'video' })).toBe(img);
  expect(peers).toHaveLength(peerCount);
});

test('rotation and changed incoming resolution preserve the stream and separate overlay controls', () => {
  const { update, container, defaults } = mountCell();
  const img = screen.getByLabelText(/^\//, { selector: 'video' });
  resize(320, 180);
  loadImage(img, 1920, 1080);
  const peerCount = peers.length;
  update({ rotationDegrees: 270 });
  expect(screen.getByLabelText(/^\//, { selector: 'video' })).toBe(img);
  expect(peers).toHaveLength(peerCount);
  expect(img.style.transform).toContain('rotate(270deg)');
  expect(parseFloat(img.style.width)).toBeCloseTo(180);
  loadImage(img, 480, 640);
  expect(parseFloat(img.style.width)).toBeCloseTo(180);
  expect(parseFloat(img.style.height)).toBeCloseTo(240);
  // Controls are siblings of the viewport, not children of the stream host.
  // eslint-disable-next-line testing-library/no-node-access
  const viewport = container.querySelector('.image-grid-viewport');
  const rotate = screen.getByRole('button', { name: /rotate camera/i });
  const close = screen.getByRole('button', { name: /close camera/i });
  expect(viewport).not.toContainElement(rotate);
  expect(viewport).not.toContainElement(close);
  expect(viewport).not.toContainElement(screen.getByText('/camera/image/compressed'));
  // eslint-disable-next-line testing-library/no-node-access
  expect(container.querySelector('[class*="rounded"]')).toBeNull();
  fireEvent.click(rotate);
  expect(defaults.onRotateClick).toHaveBeenCalledWith(0);
});

test('switching topics cancels late callbacks and hiding cancels retries', () => {
  const { update, unmount } = mountCell();
  const first = screen.getByLabelText('/camera/image/compressed', { selector: 'video' });
  const firstPeer = peers.at(-1);
  const lateError = first.onerror;
  update({ topic: '/other/image/compressed' });
  const second = screen.getByLabelText('/other/image/compressed', { selector: 'video' });
  expect(firstPeer.close).toHaveBeenCalledTimes(1);
  expect(first.onerror).toBeNull();
  expect(second).not.toBe(first);
  const count = peers.length;
  act(() => { lateError(); jest.advanceTimersByTime(500); });
  expect(peers).toHaveLength(count);
  fireEvent.error(second);
  update({ isActive: false });
  act(() => jest.advanceTimersByTime(20000));
  expect(peers).toHaveLength(count);
  expect(second).not.toBeInTheDocument();
  update({ isActive: true });
  expect(peers).toHaveLength(count + 1);
  unmount();
  expect(peers.every(peer => peer.close.mock.calls.length === 1)).toBe(true);
  expect(observers.every(observer => observer.disconnect.mock.calls.length > 0)).toBe(true);
});

test('close stops the stream immediately and an empty cell can be reselected by keyboard', () => {
  const { update, defaults } = mountCell();
  const img = screen.getByLabelText(/^\//, { selector: 'video' });
  fireEvent.click(screen.getByRole('button', { name: /close camera/i }));
  expect(defaults.onClose).toHaveBeenCalledWith(0);
  expect(img.onerror).toBeNull();
  expect(screen.queryByLabelText(/^\//, { selector: 'video' })).not.toBeInTheDocument();
  update({ topic: null });
  fireEvent.click(screen.getByRole('button', { name: /select camera/i }));
  expect(defaults.onPlusClick).toHaveBeenCalledWith(0);
});

test('brief or batched viewport changes keep the same visible camera connection', () => {
  const original = global.IntersectionObserver;
  let intersect;
  global.IntersectionObserver = class {
    constructor(callback) { intersect = callback; }
    observe() {}
    disconnect() {}
  };
  const { unmount } = mountCell();
  const enter = { isIntersecting: true };
  const leave = { isIntersecting: false };
  try {
    act(() => intersect([enter]));
    const first = screen.getByLabelText('/camera/image/compressed', { selector: 'video' });
    const peer = peers.at(-1);
    const count = peers.length;
    act(() => intersect([leave, enter]));
    act(() => jest.advanceTimersByTime(500));
    expect(first).toBeInTheDocument();
    act(() => intersect([leave]));
    act(() => jest.advanceTimersByTime(100));
    act(() => intersect([enter]));
    act(() => jest.advanceTimersByTime(500));
    expect(first).toBeInTheDocument();
    expect(peer.close).not.toHaveBeenCalled();
    expect(peers).toHaveLength(count);
    act(() => intersect([enter, leave]));
    act(() => jest.advanceTimersByTime(500));
    expect(first).not.toBeInTheDocument();
    expect(peer.close).toHaveBeenCalledTimes(1);
    act(() => intersect([enter]));
    expect(peers).toHaveLength(count + 1);
    act(() => intersect([leave]));
  } finally {
    unmount();
    global.IntersectionObserver = original;
  }
  expect(jest.getTimerCount()).toBe(0);
});

test('offscreen and background cameras release streams and retries across repeated visibility changes', () => {
  const original = global.IntersectionObserver;
  let intersect;
  const disconnect = jest.fn();
  global.IntersectionObserver = class {
    constructor(callback) { intersect = callback; }
    observe() {}
    disconnect = disconnect;
  };
  const { unmount } = mountCell();
  const setInView = (isIntersecting) => act(() => intersect([{ isIntersecting }]));
  try {
    expect(screen.queryByLabelText(/^\//, { selector: 'video' })).not.toBeInTheDocument();
    for (let i = 0; i < 25; i += 1) {
      setInView(true);
      const img = screen.getByLabelText(/^\//, { selector: 'video' });
      fireEvent.error(img);
      setInView(false);
      act(() => jest.advanceTimersByTime(20000));
      expect(screen.queryByLabelText(/^\//, { selector: 'video' })).not.toBeInTheDocument();
      expect(img.onerror).toBeNull();
    }
    setInView(true);
    expect(screen.getByLabelText(/^\//, { selector: 'video' })).toBeInTheDocument();
    Object.defineProperty(document, 'hidden', { configurable: true, value: true });
    fireEvent(document, new Event('visibilitychange'));
    expect(screen.queryByLabelText(/^\//, { selector: 'video' })).not.toBeInTheDocument();
    Object.defineProperty(document, 'hidden', { configurable: true, value: false });
    fireEvent(document, new Event('visibilitychange'));
    expect(screen.getByLabelText(/^\//, { selector: 'video' })).toBeInTheDocument();
  } finally {
    unmount();
    delete document.hidden;
    global.IntersectionObserver = original;
  }
  expect(disconnect).toHaveBeenCalled();
});

test.each([4, 6])('grid width changes rebalance %i real camera cells without recreating streams', async (count) => {
  const topics = Array.from({ length: count }, (_, idx) => `/camera-${idx}/image/compressed`);
  const getImageTopicList = jest.fn().mockResolvedValue({ success: true, image_topic_list: topics });
  useRosServiceCaller.mockReturnValue({ getImageTopicList });
  const store = configureStore({ reducer: { ros: rosReducer, tasks: () => ({ robotType: 'test' }) } });
  const view = render(<Provider store={store}><ImageGrid responsive /></Provider>);
  const images = await screen.findAllByLabelText(/^\//, { selector: 'video' });
  expect(images).toHaveLength(count);
  const peerCount = peers.length;
  const assignments = store.getState().ros.assignedImageTopics;
  const observer = observers.find((item) => item.target.classList.contains('image-grid-scroll'));
  expect(observer).toBeDefined();
  // Inspect the measured viewport's layout, which has no interactive semantics.
  // eslint-disable-next-line testing-library/no-node-access
  const layout = observer.target.querySelector('.image-grid-layout');
  for (const [width, columns] of [[916, count === 4 ? 2 : 3], [488, 2], [320, 1], [1480, count]]) {
    act(() => observer.callback([{ contentRect: { width } }]));
    expect(layout.style.gridTemplateColumns).toBe(`repeat(${columns}, minmax(0, 1fr))`);
    screen.getAllByLabelText(/^\//, { selector: 'video' }).forEach((img, idx) => {
      expect(img).toBe(images[idx]);
    });
    expect(peers).toHaveLength(peerCount);
    expect(store.getState().ros.assignedImageTopics).toBe(assignments);
  }
  expect(getImageTopicList).toHaveBeenCalledTimes(1);
  fireEvent.keyDown(screen.getByRole('group', { name: 'Move camera 1' }), { key: 'ArrowRight' });
  expect(screen.getAllByLabelText(/^\//, { selector: 'video' })[1]).toBe(images[0]);
  expect(peers).toHaveLength(peerCount);
  fireEvent.click(screen.getByRole('button', { name: 'Close camera 1' }));
  const remaining = screen.getAllByLabelText(/^\//, { selector: 'video' });
  expect(remaining).toHaveLength(count - 1);
  expect(remaining[0]).toBe(images[0]);
  expect(peers).toHaveLength(peerCount);
  view.unmount();
  expect(observer.disconnect).toHaveBeenCalledTimes(1);
});

test.each([
  '/zed/zed_node/left/image_rect_color/compressed',
  '/camera/custom/image/compressed',
  '/new_robot/overhead/stream',
])('requests only receive-only WebRTC for %s without modifying the topic', async topic => {
  offers.mockResolvedValue({ type: 'offer', sdp: 'test-offer' });
  const answer = { type: 'answer', sdp: 'test-answer' };
  const { update } = mountCell({ topic });
  await waitFor(() => expect(sockets).toHaveLength(1));
  const video = screen.getByLabelText(topic, { selector: 'video' });
  const peer = peers.at(-1);
  expect(peer.addTransceiver).toHaveBeenCalledWith('video', { direction: 'recvonly' });
  expect(video.muted).toBe(true);
  const [socket] = sockets;
  expect(socket.url).toBe(`ws://${window.location.host}/webrtc/offer`);
  expect(socket.send).not.toHaveBeenCalled();
  socket.onopen();
  expect(socket.send).toHaveBeenCalledTimes(1);
  expect(JSON.parse(socket.send.mock.calls[0][0])).toEqual({ topic, type: 'offer', sdp: 'test-offer' });
  await socket.onmessage({ data: JSON.stringify(answer) });
  expect(peer.setRemoteDescription).toHaveBeenCalledWith(answer);
  expect(socket.close).not.toHaveBeenCalled();
  expect(screen.queryByRole('img')).toBeNull();
  update({ isActive: false });
  expect(socket.close).toHaveBeenCalledTimes(1);
  expect(peer.close).toHaveBeenCalledTimes(1);
});

test.each([
  ['http://192.168.1.15:7080', 'ws://192.168.1.15:7080/webrtc/offer'],
  ['https://robot.local/', 'wss://robot.local/webrtc/offer'],
  ['wss://robot.local:8443/webrtc/offer', 'wss://robot.local:8443/webrtc/offer'],
])('standalone UI reconnects to %s without a local proxy', async (robotUrl, endpoint) => {
  offers.mockResolvedValue({ type: 'offer', sdp: 'sdp' });
  const stop = startWebRtcPreview(document.createElement('video'), '/cam', jest.fn(), robotUrl);
  await waitFor(() => expect(sockets).toHaveLength(1));
  sockets[0].onclose();
  jest.advanceTimersByTime(1000);
  await waitFor(() => expect(sockets).toHaveLength(2));
  expect(sockets.map(socket => socket.url)).toEqual([endpoint, endpoint]);
  stop();
  expect(sockets[1].close).toHaveBeenCalledTimes(1);
});

test('invalid standalone targets do not open peers', () => {
  for (const target of ['file:///camera', 'http://robot/api/', 'ws://user@robot/']) {
    expect(() => startWebRtcPreview(document.createElement('video'), '/a', jest.fn(), target))
      .toThrow(TypeError);
  }
  expect(peers).toHaveLength(0);
});

test('hiding a tile before or during negotiation cancels only its own socket', async () => {
  offers.mockResolvedValue({ type: 'offer', sdp: 'sdp' });
  const { update } = mountCell();
  await waitFor(() => expect(sockets).toHaveLength(1));
  const stale = sockets[0];
  const first = peers.at(-1);
  update({ topic: '/other' });
  await waitFor(() => expect(sockets).toHaveLength(2));
  expect(stale.close).toHaveBeenCalledTimes(1);
  stale.onopen();
  expect(stale.send).not.toHaveBeenCalled();
  await stale.onmessage({ data: '{}' });
  expect(first.setRemoteDescription).not.toHaveBeenCalled();
  const current = sockets[1];
  current.onopen();
  act(() => { stale.onclose(); stale.onerror(); });
  expect(current.close).not.toHaveBeenCalled();
  update({ isActive: false });
  expect(current.close).toHaveBeenCalledTimes(1);
  await current.onmessage({ data: '{}' });
  expect(peers.at(-1).setRemoteDescription).not.toHaveBeenCalled();
  act(() => { current.onclose(); jest.advanceTimersByTime(20000); });
  expect(sockets).toHaveLength(2);
});

test('a dropped signaling socket reconnects once and releases the old connection', async () => {
  offers.mockResolvedValue({ type: 'offer', sdp: 'sdp' });
  const { unmount } = mountCell();
  await waitFor(() => expect(sockets).toHaveLength(1));
  const peer = peers.at(-1);
  const [socket] = sockets;
  socket.onopen();
  await socket.onmessage({ data: JSON.stringify({ type: 'answer', sdp: 'answer' }) });
  fireEvent.loadedData(screen.getByLabelText(/camera\/image/, { selector: 'video' }));
  act(() => { socket.onerror(); socket.onclose(); });
  expect(peer.close).toHaveBeenCalledTimes(1);
  expect(screen.getByRole('status')).toHaveTextContent('Reconnecting');
  await act(async () => jest.advanceTimersByTime(1000));
  expect(sockets).toHaveLength(2);
  unmount();
  expect(sockets[1].close).toHaveBeenCalledTimes(1);
  jest.runAllTicks();
  expect(jest.getTimerCount()).toBe(0);
});

test('a missing first frame retries WebRTC with backoff and no image stream', () => {
  const { update } = mountCell();
  const original = screen.getByLabelText('/camera/image/compressed', { selector: 'video' });
  const peer = peers.at(-1);
  const count = peers.length;
  act(() => jest.advanceTimersByTime(7550));
  expect(peer.close).toHaveBeenCalledTimes(1);
  expect(screen.getByRole('status')).toHaveTextContent('Reconnecting');
  expect(screen.queryByRole('img')).toBeNull();
  act(() => jest.advanceTimersByTime(1000));
  expect(peers).toHaveLength(count + 1);
  fireEvent.error(original);
  act(() => jest.advanceTimersByTime(1600));
  expect(peers).toHaveLength(count + 1);
  act(() => jest.advanceTimersByTime(450));
  expect(peers).toHaveLength(count + 2);
  fireEvent.loadedData(original);
  expect(screen.queryByRole('status')).toBeNull();
  update({ isActive: false });
  act(() => jest.advanceTimersByTime(10000));
  expect(peers).toHaveLength(count + 2);
});

test('an interrupted video reconnects while a healthy video stays connected', () => {
  mountCell();
  const video = screen.getByLabelText('/camera/image/compressed', { selector: 'video' });
  const peer = peers.at(-1);
  let frame;
  video.requestVideoFrameCallback = jest.fn(callback => { frame = callback; return 8; });
  video.cancelVideoFrameCallback = jest.fn();
  fireEvent.loadedData(video);
  act(() => { jest.advanceTimersByTime(1500); frame(); jest.advanceTimersByTime(1200); });
  expect(peer.close).not.toHaveBeenCalled();
  act(() => jest.advanceTimersByTime(900));
  expect(peer.close).toHaveBeenCalledTimes(1);
  expect(video.cancelVideoFrameCallback).toHaveBeenCalledWith(8);
  act(() => jest.advanceTimersByTime(1000));
  expect(peers.at(-1)).not.toBe(peer);
  expect(screen.queryByRole('img')).toBeNull();
});

test('an unsupported browser reports the issue without trying another transport', () => {
  window.RTCPeerConnection = undefined;
  mountCell();
  expect(screen.getByRole('status')).toHaveTextContent('H.264 video is unavailable');
  expect(offers).not.toHaveBeenCalled();
  expect(screen.queryByRole('img')).toBeNull();
});
