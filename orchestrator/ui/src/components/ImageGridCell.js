// Copyright 2025 ROBOTIS CO., LTD.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Author: Kiwoong Park

import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import useDocumentVisible from '../hooks/useDocumentVisible';
import { MdAdd, MdClose, MdRotate90DegreesCw, MdOpenInFull } from 'react-icons/md';
import { useSelector } from 'react-redux';
import { CYCLO_WEB_VIDEO_SERVER_PORT } from '../config/runtimeConfig';
import './ImageGrid.css';

// Match the camera topics in the FFW configurations independently of tile
// order, rotation, and asynchronously loaded display labels.
const streamFormats = (topic) => {
  // Preserve the previous URL, including Q50 for the server's raw fallback.
  const original = 'quality=50&type=ros_compressed&default_transport=compressed';
  const head = /^\/zed\/zed_node\/(left|right)\/image_rect_color\/compressed$/.test(topic);
  const wrist = /^\/camera_(left|right)\/camera_\1\/color\/image_rect_raw\/compressed$/.test(topic);
  if (!head && !wrist) return [original];

  const height = head ? 360 : 480;
  return [
    // The plugin decodes directly to 640px YUV and caps the preview at 15 Hz, Q60.
    `type=cyclo_preview&height=${height}`,
    // Older servers lack the plugin. Their MJPEG path needs a visible base topic.
    `type=mjpeg&width=640&height=${height}&quality=60&default_transport=compressed&qos_profile=sensor_data`,
    original,
  ];
};

const normalizeRotationDegrees = (value) => {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return 0;
  return ((Math.round(numeric) % 360) + 360) % 360;
};

export default function ImageGridCell({
  topic,
  label,
  rotationDegrees = 0,
  onRotateClick,
  idx,
  onClose,
  onPlusClick,
  isActive = true,
  style = {},
  onImageSize,
  dragHandleProps,
  resizeHandleProps,
  dropTarget = false,
}) {
  const rotation = normalizeRotationDegrees(rotationDegrees);
  const rosHost = useSelector((state) => state.ros.rosHost);
  const containerRef = useRef(null);
  const documentVisible = useDocumentVisible();
  const [inViewport, setInViewport] = useState(() => typeof IntersectionObserver === 'undefined');
  const streamActive = isActive && documentVisible && inViewport;
  const imageRef = useRef(null);
  const fitImageRef = useRef(() => {});
  const stopStreamRef = useRef(() => {});
  const hasTopic = Boolean(topic && topic.trim());
  const imageSizeCallback = useRef(onImageSize);
  imageSizeCallback.current = onImageSize;

  useEffect(() => {
    if (typeof IntersectionObserver === 'undefined') return undefined;
    const observer = new IntersectionObserver(([entry]) => {
      setInViewport(entry.isIntersecting);
    });
    observer.observe(containerRef.current);
    return () => observer.disconnect();
  }, []);

  // Geometry only: neither rotation nor ResizeObserver can restart the stream.
  useLayoutEffect(() => {
    const container = containerRef.current;
    const fitImage = () => {
      const img = imageRef.current;
      if (!img) return;
      const { width, height } = container.getBoundingClientRect();
      const naturalWidth = img.naturalWidth;
      const naturalHeight = img.naturalHeight;
      img.style.transform = `translate(-50%, -50%) rotate(${rotation}deg)`;
      if (!naturalWidth || !naturalHeight || !width || !height) return;
      // Fit the rotated natural bounds, not an assumed camera aspect ratio.
      const radians = rotation * Math.PI / 180;
      const cos = Math.abs(Math.cos(radians));
      const sin = Math.abs(Math.sin(radians));
      const scale = Math.min(
        width / (naturalWidth * cos + naturalHeight * sin),
        height / (naturalWidth * sin + naturalHeight * cos)
      );
      img.style.width = `${naturalWidth * scale}px`;
      img.style.height = `${naturalHeight * scale}px`;
    };
    fitImageRef.current = fitImage;
    fitImage();
    const observer = new ResizeObserver(fitImage);
    observer.observe(container);
    return () => observer.disconnect();
  }, [rotation]);

  useEffect(() => {
    if (!hasTopic || !streamActive) return;
    const container = containerRef.current;
    let cancelled = false;
    let retryTimer;
    let firstFrameTimer;
    let retries = 0;
    const formats = streamFormats(topic);
    let format = 0;
    let receivedFrame = false;

    const removeImage = () => {
      clearTimeout(firstFrameTimer);
      const img = imageRef.current;
      if (!img) return;
      img.onerror = null;
      img.onload = null;
      img.src = '';
      img.remove();
      imageRef.current = null;
    };
    const stopStream = () => {
      cancelled = true;
      clearTimeout(retryTimer);
      removeImage();
    };
    stopStreamRef.current = stopStream;

    const createImage = () => {
      if (cancelled) return;
      removeImage();
      const img = document.createElement('img');
      img.alt = topic;
      img.draggable = false;
      img.className = 'image-grid-stream';
      img.style.objectFit = 'contain';
      img.onload = () => {
        if (cancelled || imageRef.current !== img) return;
        clearTimeout(firstFrameTimer);
        receivedFrame = true;
        retries = 0;
        clearTimeout(retryTimer);
        retryTimer = undefined;
        imageSizeCallback.current?.(topic, img.naturalWidth, img.naturalHeight);
        fitImageRef.current();
      };
      img.onerror = () => {
        if (cancelled || imageRef.current !== img || retryTimer !== undefined || retries >= 5) return;
        if (!receivedFrame && format + 1 < formats.length) {
          format += 1;
          createImage();
          return;
        }
        const delay = Math.min(1000 * (2 ** retries), 8000);
        retries += 1;
        retryTimer = setTimeout(() => {
          retryTimer = undefined;
          if (!receivedFrame) format = 0;
          createImage();
        }, delay);
      };
      imageRef.current = img;
      container.appendChild(img);
      fitImageRef.current();
      // web_video_server requires literal slashes and the base image topic.
      const streamTopic = topic.endsWith('/compressed') ? topic.slice(0, -11) : topic;
      // On a compressed-only graph the stock server can close an empty
      // multipart response without Chrome firing an image error.
      if (!receivedFrame && formats[format].startsWith('type=mjpeg&')) {
        firstFrameTimer = setTimeout(() => {
          if (!img.naturalWidth) img.onerror?.();
        }, 2000);
      }
      img.src = `http://${rosHost}:${CYCLO_WEB_VIDEO_SERVER_PORT}/stream?${formats[format]}&topic=${streamTopic}&t=${Date.now()}`;
    };
    createImage();
    return stopStream;
  }, [topic, hasTopic, streamActive, rosHost]);

  return (
    <div className={`image-grid-cell${dropTarget ? ' image-grid-drop-target' : ''}`} data-cell-idx={idx} data-camera-topic={topic} style={style}>
      {hasTopic && <div className="image-grid-toolbar">
        <span className="image-grid-topic" title={topic}>{label || topic}</span>
          <div className="image-grid-actions">
            <button
              type="button"
              className="image-grid-tool"
              aria-label={`Rotate camera ${idx + 1}`}
              title={`Rotate 90 degrees clockwise (current: ${rotation} degrees)`}
              onClick={() => onRotateClick?.(idx)}
            >
              <MdRotate90DegreesCw size={20} />
            </button>
            <button
              type="button"
              className="image-grid-tool"
              aria-label={`Close camera ${idx + 1}`}
              title="Close camera"
              onClick={() => { stopStreamRef.current(); onClose(idx); }}
            >
              <MdClose size={20} />
            </button>
          </div>
      </div>}
      <div ref={containerRef}
        className={`image-grid-viewport${hasTopic && dragHandleProps ? ' image-grid-draggable' : ''}`}
        role={hasTopic && dragHandleProps ? 'group' : undefined}
        tabIndex={hasTopic && dragHandleProps ? 0 : undefined}
        aria-label={hasTopic && dragHandleProps ? `Move camera ${idx + 1}` : undefined}
        {...(hasTopic ? dragHandleProps : {})}>
        {!hasTopic && (
          <button
            type="button"
            className="image-grid-select"
            aria-label={`Select camera ${idx + 1}`}
            title="Select camera"
            onClick={() => onPlusClick(idx)}
          >
            <MdAdd size={36} />
          </button>
        )}
      </div>
      {hasTopic && resizeHandleProps && (
        <button type="button" className="image-grid-resize-handle"
          aria-label={`Resize camera ${idx + 1}`} title="Resize camera; arrow keys adjust size"
          {...resizeHandleProps}><MdOpenInFull size={17} /></button>
      )}
    </div>
  );
}
