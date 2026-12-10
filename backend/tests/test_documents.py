"""Document decoding, PDF rendering and upload-safety limits."""

from __future__ import annotations

import pytest

from app.config import Settings
from app.documents import describe, detect_kind, render_pages
from app.errors import DocumentError

from .helpers import jpeg_bytes, pdf_bytes, png_bytes


def settings(**overrides) -> Settings:
    base = {"max_upload_mb": 5, "max_pdf_pages": 20, "max_page_pixels": 40_000_000, "pdf_render_dpi": 200}
    base.update(overrides)
    return Settings(**base)


@pytest.mark.parametrize(
    "data,expected",
    [(png_bytes(), "image"), (jpeg_bytes(), "image"), (pdf_bytes(pages=1), "pdf")],
)
def test_detect_kind_uses_file_signature(data: bytes, expected: str):
    assert detect_kind(data) == expected


def test_unsupported_type_is_rejected():
    with pytest.raises(DocumentError) as error:
        detect_kind(b"hello world")
    assert error.value.code == "unsupported_type"
    assert error.value.status_code == 415


def test_detect_kind_ignores_extension_like_garbage():
    # A text file named .png must still be rejected: only signatures count.
    with pytest.raises(DocumentError):
        detect_kind(b"PNG but not really")


def test_image_description():
    info = describe(png_bytes(700, 500), settings())
    assert info.kind == "image"
    assert info.page_count == 1
    assert info.sizes == [(700, 500)]
    assert info.render_dpi is None


def test_pdf_rotation_swaps_rendered_dimensions():
    # A 300 x 400 point page rotated by 90 degrees renders as a landscape page.
    data = pdf_bytes(pages=1, width=300, height=400, rotation=90)
    info = describe(data, settings())
    pages = render_pages(data, settings(), [1])
    assert info.sizes == [pages[0].image.size]
    width, height = info.sizes[0]
    assert width > height
    assert abs(width / height - 400 / 300) < 0.01
    assert pages[0].render_dpi == 200


def test_pdf_page_count_limit():
    with pytest.raises(DocumentError) as error:
        describe(pdf_bytes(pages=3), settings(max_pdf_pages=2))
    assert error.value.code == "too_many_pages"


def test_pdf_page_selection_is_validated():
    with pytest.raises(DocumentError) as error:
        render_pages(pdf_bytes(pages=2), settings(), [5])
    assert error.value.code == "invalid_page_selection"


def test_invalid_dpi_is_rejected():
    with pytest.raises(DocumentError) as error:
        render_pages(pdf_bytes(pages=1), settings(), [1], 1000)
    assert error.value.code == "invalid_dpi"


def test_malformed_pdf_is_rejected():
    with pytest.raises(DocumentError) as error:
        describe(b"%PDF-1.7\nthis is not a pdf", settings())
    assert error.value.code in {"malformed_pdf", "empty_pdf"}


def test_malformed_png_is_rejected():
    with pytest.raises(DocumentError) as error:
        describe(b"\x89PNG\r\n\x1a\nbroken", settings())
    assert error.value.code == "malformed_image"


def test_tiny_image_is_rejected():
    with pytest.raises(DocumentError) as error:
        describe(png_bytes(4, 4), settings())
    assert error.value.code == "image_too_small"


def test_image_pixel_limit():
    with pytest.raises(DocumentError) as error:
        describe(png_bytes(600, 400), settings(max_page_pixels=100_000))
    assert error.value.code == "image_too_large"


def test_page_render_pixel_limit():
    with pytest.raises(DocumentError) as error:
        render_pages(pdf_bytes(pages=1), settings(max_page_pixels=200_000), [1], 300)
    assert error.value.code == "page_too_large"
