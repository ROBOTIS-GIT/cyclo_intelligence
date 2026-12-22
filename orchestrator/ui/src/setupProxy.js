// Copyright 2026 ROBOTIS CO., LTD.
// SPDX-License-Identifier: Apache-2.0

const { createProxyMiddleware } = require('http-proxy-middleware');

// Mirror nginx's signaling route and overwrite the client address on upgrade.
module.exports = function setupProxy(app) {
  const port = Number(process.env.CYCLO_WEB_VIDEO_SERVER_PORT) || 7085;
  // Mount on all requests so the first page load installs the upgrade
  // listener. Only the signaling path may be forwarded, including upgrades.
  app.use(createProxyMiddleware(path => path === '/webrtc/offer', {
    target: `http://127.0.0.1:${port}`,
    ws: true,
    onProxyReqWs: (proxyReq, req) => {
      proxyReq.setHeader('X-Real-IP', req.socket.remoteAddress.replace(/^::ffff:/, ''));
    },
    pathRewrite: () => '/offer',
    proxyTimeout: 10000,
  }));
};
