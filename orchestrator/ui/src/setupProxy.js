// Copyright 2026 ROBOTIS CO., LTD.
// SPDX-License-Identifier: Apache-2.0

const { createProxyMiddleware } = require('http-proxy-middleware');

// Mirror the nginx signaling route during local development. Keep Host and
// Origin intact so that the preview server can enforce the same-origin check.
module.exports = function setupProxy(app) {
  const port = Number(process.env.CYCLO_WEB_VIDEO_SERVER_PORT) || 7085;
  app.post('/webrtc/offer', createProxyMiddleware({
    target: `http://127.0.0.1:${port}`,
    pathRewrite: () => '/offer',
    proxyTimeout: 10000,
  }));
};
