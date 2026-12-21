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
import { startWebRtcPreview } from './webrtcPreview';
import './ImageGrid.css';

// Keep WebRTC connected across short scroll and resize transitions.
const OFFSCREEN_GRACE_MS = 200;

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
  const [streamStatus, setStreamStatus] = useState('');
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
    let pendingHide;
    const observer = new IntersectionObserver((entries) => {
      // A single tile can leave and re-enter before the observer delivers its batch.
      const latest = entries[entries.length - 1];
      clearTimeout(pendingHide);
      if (latest.isIntersecting) setInViewport(true);
      else pendingHide = setTimeout(() => setInViewport(false), OFFSCREEN_GRACE_MS);
    });
    observer.observe(containerRef.current);
    return () => {
      observer.disconnect();
      clearTimeout(pendingHide);
    };
  }, []);

  // Geometry only: neither rotation nor ResizeObserver can restart the stream.
  useLayoutEffect(() => {
    const container = containerRef.current;
    const fitImage = () => {
      const img = imageRef.current;
      if (!img) return;
      const { width, height } = container.getBoundingClientRect();
      const naturalWidth = img.videoWidth;
      const naturalHeight = img.videoHeight;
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
    const video = document.createElement('video');
    video.className = 'image-grid-stream';
    video.setAttribute('aria-label', topic);
    video.autoplay = true;
    video.muted = true;
    video.playsInline = true;
    video.draggable = false;
    video.disablePictureInPicture = true;
    video.style.objectFit = 'contain';
    video.onresize = () => {
      if (imageRef.current !== video || !video.videoWidth) return;
      imageSizeCallback.current?.(topic, video.videoWidth, video.videoHeight);
      fitImageRef.current();
    };
    imageRef.current = video;
    container.appendChild(video);
    setStreamStatus('');
    const disconnect = startWebRtcPreview(video, topic, setStreamStatus);
    const stop = () => {
      video.onresize = null;
      disconnect();
      video.remove();
      imageRef.current = null;
    };
    stopStreamRef.current = stop;
    return stop;
  }, [topic, hasTopic, streamActive]);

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
        {hasTopic && streamActive && streamStatus && (
          <span className="image-grid-stream-status" role="status">{streamStatus}</span>
        )}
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
