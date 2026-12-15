"""A page is re-uploaded when only a file it links to (PDF, image) changes."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from mkdocstocanvas.models.page import MarkdownPage
from mkdocstocanvas.uploaders.pages import PageUploader


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    docs = tmp_path / "docs"
    (docs / "exams").mkdir(parents=True)
    (docs / "exams" / "exams.md").write_text(
        "# Exams\n\n"
        "[questions](./exam.pdf) ![figure](fig.png) "
        "[again](exam.pdf) [web](https://example.com/x.pdf) "
        "[page](other.md) [gone](missing.pdf)\n"
    )
    (docs / "exams" / "exam.pdf").write_bytes(b"%PDF old")
    (docs / "exams" / "fig.png").write_bytes(b"png")
    (docs / "exams" / "other.md").write_text("# Other\n")
    (docs / "plain.md").write_text("# Plain\n\n[web](https://example.com)\n")
    return docs


def _client() -> MagicMock:
    client = MagicMock()
    client.base_url = "https://canvas.example.com"
    client.course_id = "123"
    client.test_connection.return_value = (True, "Connected")
    client.find_existing_file.return_value = None
    client.upload_file.side_effect = lambda path, folder: (
        f"https://canvas.example.com/courses/123/files/{path.name}?wrap=1"
    )
    client.create_or_update_page.side_effect = lambda title, html, **_: (
        f"https://canvas.example.com/courses/123/pages/{title.lower()}",
        title.lower(),
    )
    return client


def _uploader(tmp_path: Path, client: MagicMock) -> PageUploader:
    uploader = PageUploader(client, cache=str(tmp_path / "state.json"))
    uploader._rebuild_cache_if_empty = lambda: None  # type: ignore[method-assign]
    return uploader


def _page(docs: Path) -> MarkdownPage:
    return MarkdownPage(docs / "exams" / "exams.md", docs)


class TestPageHash:
    def test_page_without_local_assets_keeps_plain_hash(
        self, tmp_path: Path, docs: Path
    ):
        uploader = _uploader(tmp_path, _client())
        page = MarkdownPage(docs / "plain.md", docs)
        assert uploader._page_hash(page) == page.md5

    def test_linked_assets_are_local_files_only_and_unique(
        self, tmp_path: Path, docs: Path
    ):
        uploader = _uploader(tmp_path, _client())
        rels = [rel.as_posix() for _, rel in uploader._linked_assets(_page(docs))]
        assert rels == ["exams/exam.pdf", "exams/fig.png"]

    def test_changing_a_linked_file_changes_the_hash(self, tmp_path: Path, docs: Path):
        uploader = _uploader(tmp_path, _client())
        before = uploader._page_hash(_page(docs))
        assert before != _page(docs).md5

        (docs / "exams" / "exam.pdf").write_bytes(b"%PDF new")

        assert uploader._page_hash(_page(docs)) != before

    def test_unlinked_file_does_not_change_the_hash(self, tmp_path: Path, docs: Path):
        uploader = _uploader(tmp_path, _client())
        before = uploader._page_hash(_page(docs))

        (docs / "exams" / "unrelated.pdf").write_bytes(b"%PDF other")

        assert uploader._page_hash(_page(docs)) == before


class TestIncrementalUpload:
    def test_only_a_changed_pdf_triggers_reupload(self, tmp_path: Path, docs: Path):
        client = _client()
        uploader = _uploader(tmp_path, client)
        uploader.upload_all_pages([_page(docs)])

        # Nothing changed: the page is skipped.
        assert not uploader._needs_upload(_page(docs))

        # Only the linked PDF changes: the page must be re-uploaded so the
        # new file is sent to Canvas.
        (docs / "exams" / "exam.pdf").write_bytes(b"%PDF new")
        assert uploader._needs_upload(_page(docs))

        client.upload_file.reset_mock()
        uploader.upload_all_pages([_page(docs)])
        uploaded = [c.args[0].name for c in client.upload_file.call_args_list]
        assert uploaded == ["exam.pdf"]
        assert not uploader._needs_upload(_page(docs))

    def test_marker_carries_the_page_hash(self, tmp_path: Path, docs: Path):
        uploader = _uploader(tmp_path, _client())
        page = _page(docs)
        html = uploader._prepare_content(page)
        assert f'data-md5="{uploader._page_hash(page)}"' in html
