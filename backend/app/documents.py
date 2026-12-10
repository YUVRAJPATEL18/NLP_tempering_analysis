"""Decode uploaded images and PDFs without persistent retention.

Uploads are processed locally. The web framework may temporarily buffer an upload in a
system temporary file while parsing; that buffer is closed when the request ends. PDFs are
rendered locally with PyMuPDF, so document bytes are never sent to a third-party service.
"""

from __future__ import annotations

import io
import math
import threading
from dataclasses import dataclass
from typing import Iterable

import pymupdf as fitz  # PyMuPDF, used locally only
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import Settings
from .errors import DocumentError

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
PDF_MAGIC = b"%PDF"

_PDF_LOCK = threading.Lock()
_PILLOW_LIMIT_LOCK = threading.Lock()


@dataclass
class PageImage:
    page_number: int
    image: Image.Image
    render_dpi: int | None  # None for raster uploads (native pixels)


@dataclass
class DocumentInfo:
    kind: str
    page_count: int
    sizes: list[tuple[int, int]]  # (width, height) in the analysis pixel frame
    render_dpi: int | None


def detect_kind(data: bytes) -> str:
    if data.startswith(PNG_MAGIC) or data.startswith(JPEG_MAGIC):
        return "image"
    if data.lstrip()[:4] == PDF_MAGIC:
        return "pdf"
    raise DocumentError(
        "unsupported_type",
        "Unsupported file type. Upload a PNG, JPG, JPEG, or PDF file.",
        status_code=415,
        hint="The file signature is checked, not the file extension.",
    )


def _to_rgb_white_bg(image: Image.Image) -> Image.Image:
    """Convert to RGB, compositing any alpha/transparency channel onto white paper."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def _open_raster(data: bytes, settings: Settings) -> Image.Image:
    # Pillow's bomb guard is process-global; serialize changes and check dimensions before decoding.
    with _PILLOW_LIMIT_LOCK:
        previous_limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = settings.max_page_pixels
        try:
            with Image.open(io.BytesIO(data)) as opened:
                width, height = opened.size
                if width * height > settings.max_page_pixels:
                    raise DocumentError(
                        "image_too_large",
                        "Image exceeds the configured pixel limit.",
                        hint=f"Limit: {settings.max_page_pixels:,} pixels. Resize the image before upload.",
                    )
                opened.load()
                transposed = ImageOps.exif_transpose(opened)
                image = _to_rgb_white_bg(transposed)
        except DocumentError:
            raise
        except Image.DecompressionBombError as exc:
            raise DocumentError(
                "image_too_large",
                "Image exceeds the configured pixel limit.",
                hint=f"Limit: {settings.max_page_pixels:,} pixels. Resize the image before upload.",
            ) from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise DocumentError(
                "malformed_image",
                "The image could not be decoded. It may be truncated or corrupt.",
            ) from exc
        finally:
            Image.MAX_IMAGE_PIXELS = previous_limit
    if image.width * image.height > settings.max_page_pixels:
        raise DocumentError(
            "image_too_large",
            "Image exceeds the configured pixel limit.",
            hint=f"Limit: {settings.max_page_pixels:,} pixels.",
        )
    if image.width < 8 or image.height < 8:
        raise DocumentError("image_too_small", "Image is too small to screen (minimum 8 x 8 pixels).")
    return image


def _open_pdf(data: bytes) -> "fitz.Document":
    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - PyMuPDF raises several types
        raise DocumentError(
            "malformed_pdf",
            "The PDF could not be opened. It may be truncated, corrupt, or password protected.",
        ) from exc
    if document.needs_pass:
        document.close()
        raise DocumentError("encrypted_pdf", "Password-protected PDFs are not supported.")
    if document.page_count == 0:
        document.close()
        raise DocumentError("empty_pdf", "The PDF has no pages.")
    return document


def describe(data: bytes, settings: Settings) -> DocumentInfo:
    """Cheap structural description used by the page-selection UI (no inference)."""
    kind = detect_kind(data)
    if kind == "image":
        image = _open_raster(data, settings)
        info = DocumentInfo(kind="image", page_count=1, sizes=[(image.width, image.height)], render_dpi=None)
        image.close()
        return info

    with _PDF_LOCK:
        document = _open_pdf(data)
        try:
            if document.page_count > settings.max_pdf_pages:
                raise DocumentError(
                    "too_many_pages",
                    f"The PDF has {document.page_count} pages; the limit is {settings.max_pdf_pages}.",
                    hint="Split the document or raise MAX_PDF_PAGES if your deployment can handle it.",
                )
            # Sizes use the same rendered pixel frame as /predict so the UI can rely on it.
            scale = settings.pdf_render_dpi / 72.0
            sizes: list[tuple[int, int]] = []
            for page in document:
                rect = page.rect  # already accounts for /Rotate
                sizes.append((math.ceil(rect.width * scale), math.ceil(rect.height * scale)))
            return DocumentInfo(
                kind="pdf",
                page_count=document.page_count,
                sizes=sizes,
                render_dpi=settings.pdf_render_dpi,
            )
        finally:
            document.close()


def render_pages(
    data: bytes,
    settings: Settings,
    pages: Iterable[int],
    dpi: int | None = None,
) -> list[PageImage]:
    """Decode the requested 1-based pages into RGB images."""
    kind = detect_kind(data)
    selected = list(pages)

    if kind == "image":
        if selected not in ([], [1]):
            raise DocumentError("invalid_page_selection", "This file has only page 1.")
        return [PageImage(page_number=1, image=_open_raster(data, settings), render_dpi=None)]

    render_dpi = settings.pdf_render_dpi if dpi is None else int(dpi)
    if not 72 <= render_dpi <= 400:
        raise DocumentError(
            "invalid_dpi",
            "Render DPI must be between 72 and 400.",
            hint="The default is 200 DPI.",
        )

    with _PDF_LOCK:
        document = _open_pdf(data)
        try:
            if document.page_count > settings.max_pdf_pages:
                raise DocumentError(
                    "too_many_pages",
                    f"The PDF has {document.page_count} pages; the limit is {settings.max_pdf_pages}.",
                )
            zoom = render_dpi / 72.0
            rendered: list[PageImage] = []
            try:
                for page_number in selected:
                    if not 1 <= page_number <= document.page_count:
                        raise DocumentError(
                            "invalid_page_selection",
                            f"Page {page_number} is outside 1-{document.page_count}.",
                        )
                    page = document.load_page(page_number - 1)
                    rect = page.rect
                    pixels = math.ceil(rect.width * zoom) * math.ceil(rect.height * zoom)
                    if pixels > settings.max_page_pixels:
                        raise DocumentError(
                            "page_too_large",
                            f"Page {page_number} at {render_dpi} DPI is larger than the pixel limit.",
                            hint="Lower the render DPI or raise MAX_PAGE_PIXELS.",
                        )
                    try:
                        pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False, colorspace=fitz.csRGB)
                    except Exception as exc:  # noqa: BLE001
                        raise DocumentError(
                            "page_render_failed",
                            f"Page {page_number} could not be rendered.",
                        ) from exc
                    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                    rendered.append(PageImage(page_number=page_number, image=image, render_dpi=render_dpi))
            except BaseException:
                for page in rendered:
                    page.image.close()
                raise
            return rendered
        finally:
            document.close()
