import { useId } from "react";
import { useEffect, useRef, useState } from "react";
import type { PageResult, RankedTile } from "../types";

type Props = {
  page: PageResult;
  focus: RankedTile | null;
};

const ZOOM_LEVELS = [1, 1.5, 2, 3];

export default function DocumentViewer({ page, focus }: Props) {
  const headingId = useId();
  const [zoom, setZoom] = useState(1);
  const [showCandidates, setShowCandidates] = useState(true);
  const [showBelow, setShowBelow] = useState(false);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const viewportRef = useRef<HTMLDivElement>(null);
  const drag = useRef<{ startX: number; startY: number; left: number; top: number } | null>(null);

  function fitZoom(): number {
    const viewport = viewportRef.current;
    if (!viewport) {
      return 1;
    }
    return Math.min(1, Math.max(0.15, (viewport.clientWidth - 28) / page.preview.width));
  }

  useEffect(() => {
    setShowBelow(false);
    const frame = requestAnimationFrame(() => {
      setZoom(fitZoom());
      viewportRef.current?.scrollTo({ left: 0, top: 0 });
    });
    return () => cancelAnimationFrame(frame);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page.page_number, page.preview.data_base64]);

  useEffect(() => {
    if (!focus) {
      return;
    }
    const viewport = viewportRef.current;
    if (!viewport) {
      return;
    }
    setZoom((current) => Math.max(current, 1.5));
    const frame = requestAnimationFrame(() => {
      const centerX = ((focus.x + focus.width / 2) / page.width) * viewport.scrollWidth;
      const centerY = ((focus.y + focus.height / 2) / page.height) * viewport.scrollHeight;
      viewport.scrollTo({
        left: Math.max(0, centerX - viewport.clientWidth / 2),
        top: Math.max(0, centerY - viewport.clientHeight / 2),
        behavior: "smooth",
      });
    });
    return () => cancelAnimationFrame(frame);
  }, [focus, page.width, page.height]);

  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport) {
      return;
    }
    viewport.scrollTo({ left: 0, top: 0 });
  }, [zoom]);

  const boxes: { tile: RankedTile; below: boolean }[] = [
    ...page.candidate_tiles.map((tile) => ({ tile: { ...tile, above_threshold: true }, below: false })),
    ...(showBelow
      ? page.ranked_tiles.filter((tile) => !tile.above_threshold).map((tile) => ({ tile, below: true }))
      : []),
  ];

  function boxStyle(tile: RankedTile) {
    return {
      left: `${(tile.x / page.width) * 100}%`,
      top: `${(tile.y / page.height) * 100}%`,
      width: `${(tile.width / page.width) * 100}%`,
      height: `${(tile.height / page.height) * 100}%`,
    };
  }

  function startDrag(event: React.PointerEvent<HTMLDivElement>) {
    if (event.button !== 0) {
      return;
    }
    const viewport = viewportRef.current;
    if (!viewport) {
      return;
    }
    drag.current = {
      startX: event.clientX,
      startY: event.clientY,
      left: viewport.scrollLeft,
      top: viewport.scrollTop,
    };
    viewport.setPointerCapture(event.pointerId);
  }

  function moveDrag(event: React.PointerEvent<HTMLDivElement>) {
    const viewport = viewportRef.current;
    if (!drag.current || !viewport) {
      return;
    }
    viewport.scrollLeft = drag.current.left - (event.clientX - drag.current.startX);
    viewport.scrollTop = drag.current.top - (event.clientY - drag.current.startY);
  }

  function endDrag(event: React.PointerEvent<HTMLDivElement>) {
    if (drag.current) {
      drag.current = null;
      viewportRef.current?.releasePointerCapture(event.pointerId);
    }
  }

  return (
    <section className="viewer" aria-labelledby={headingId}>
      <div className="viewer-toolbar">
        <h2 id={headingId} className="viewer-title">
          Page {page.page_number} preview
        </h2>
        <div className="viewer-controls">
          <div className="zoom-group" role="group" aria-label="Zoom">
            <button type="button" className="btn btn-quiet btn-small" onClick={() => setZoom(fitZoom())}>
              Fit width
            </button>
            {ZOOM_LEVELS.map((level) => (
              <button
                key={level}
                type="button"
                className="btn btn-quiet btn-small"
                aria-pressed={Math.abs(zoom - level) < 0.01}
                onClick={() => setZoom(level)}
              >
                {Math.round(level * 100)}%
              </button>
            ))}
          </div>
          <label className="check">
            <input type="checkbox" checked={showHeatmap} onChange={(event) => setShowHeatmap(event.target.checked)} />
            <span>Model heatmap</span>
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={showCandidates}
              onChange={(event) => setShowCandidates(event.target.checked)}
            />
            <span>Candidate tiles</span>
          </label>
          <label className="check">
            <input type="checkbox" checked={showBelow} onChange={(event) => setShowBelow(event.target.checked)} />
            <span>Also mark top tiles below threshold</span>
          </label>
        </div>
      </div>

      <div
        ref={viewportRef}
        className="viewer-viewport"
        tabIndex={0}
        role="group"
        aria-label={`Page ${page.page_number} preview. Scroll or drag to pan, use the zoom buttons to magnify.`}
        onPointerDown={startDrag}
        onPointerMove={moveDrag}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
      >
        <div className="page-surface" style={{ width: `${page.preview.width * zoom}px` }}>
          <img
            src={`data:${page.preview.mime_type};base64,${page.preview.data_base64}`}
            width={page.preview.width}
            height={page.preview.height}
            alt={`Rendered preview of page ${page.page_number}`}
            draggable={false}
          />
          {showHeatmap && (
            <img
              className="heatmap-layer"
              src={`data:${page.heatmap.mime_type};base64,${page.heatmap.data_base64}`}
              alt=""
              aria-hidden="true"
              draggable={false}
            />
          )}
          <div className="overlay" aria-hidden="true">
            {page.score_basis === "selected_region" && page.ranked_tiles.map(tile => (
              <div key="checked" className="box box-below" style={boxStyle(tile)}>
                <span className="box-tag">Checked</span>
              </div>
            ))}
            {showCandidates && page.score_basis !== "selected_region" &&
              boxes
                .filter((box) => !box.below)
                .map(({ tile }) => (
                  <div key={`candidate-${tile.rank}-${tile.x}-${tile.y}`} className="box box-candidate" style={boxStyle(tile)}>
                    <span className="box-tag">{tile.rank}</span>
                  </div>
                ))}
            {showBelow &&
              boxes
                .filter((box) => box.below)
                .map(({ tile }) => (
                  <div key={`below-${tile.rank}-${tile.x}-${tile.y}`} className="box box-below" style={boxStyle(tile)}>
                    <span className="box-tag">{tile.rank}</span>
                  </div>
                ))}
          </div>
        </div>
      </div>

      <p className="caption">
        The heatmap is the model's pixel probability output, blended over the page. It is approximate model attention, not
        a verified edit mask, not a ground-truth annotation, and not an exact forensic boundary. Boxes are coarse
        screening tiles.
      </p>
    </section>
  );
}
