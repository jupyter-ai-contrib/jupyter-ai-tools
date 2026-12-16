from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from jupyter_ai_tools import utils


@pytest.mark.asyncio
@pytest.mark.parametrize("alias", ["relative", "absolute", "home"])
async def test_frontend_uses_jupyter_api_path(tmp_path, monkeypatch, alias):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(utils, "get_serverapp", lambda: SimpleNamespace(root_dir=str(tmp_path)))
    command = AsyncMock(return_value={"success": True})
    monkeypatch.setattr("jupyterlab_commands_toolkit.tools.execute_command", command)
    path = {
        "relative": "dir/My%20Notebook.ipynb",
        "absolute": str(tmp_path / "dir/My Notebook.ipynb"),
        "home": "~/dir/My Notebook.ipynb",
    }[alias]
    await utils.run_lab_command("test:open", {"notebookPath": path})
    command.assert_awaited_once_with("test:open", {"notebookPath": "dir/My Notebook.ipynb"})


def test_rejects_paths_outside_jupyter_root(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "get_serverapp", lambda: SimpleNamespace(root_dir=str(tmp_path)))
    with pytest.raises(ValueError, match="inside the Jupyter root"):
        utils.notebook_api_path(str(tmp_path.parent / "notebook.ipynb"))


def test_root_alias_preserves_notebook_path(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    (root / "internal").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    root_alias = tmp_path / "root-alias"
    shared = root / "shared"
    nested_alias = root / "nested-alias"
    shortcut = tmp_path / "shortcut"
    try:
        root_alias.symlink_to(root, target_is_directory=True)
        shared.symlink_to(outside, target_is_directory=True)
        nested_alias.symlink_to(root, target_is_directory=True)
        shortcut.symlink_to(root / "internal", target_is_directory=True)
    except OSError as error:
        pytest.skip(f"Directory symlinks are unavailable: {error}")

    app = SimpleNamespace(root_dir=str(root))
    monkeypatch.setattr(utils, "get_serverapp", lambda: app)
    assert utils.notebook_api_path(str(root_alias / "shared/demo.ipynb")) == "shared/demo.ipynb"
    assert (
        utils.notebook_api_path(str(root_alias / "nested-alias/demo.ipynb"))
        == "nested-alias/demo.ipynb"
    )
    with pytest.raises(ValueError, match="inside the Jupyter root"):
        utils.notebook_api_path(str(shortcut / "demo.ipynb"))

    app.root_dir = str(root_alias)
    assert utils.notebook_api_path(str(root / "demo.ipynb")) == "demo.ipynb"
