"""Tests for reading notebook cells by cell_id or execution_count."""

import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from jupyter_ai_tools.toolkits.notebook import read_cell, read_cell_json

pytestmark = pytest.mark.asyncio


def _sample_notebook() -> dict:
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "id": "md-intro",
                "metadata": {},
                "source": "# Overview",
                # Stray key on non-code cell should never match execution_count lookup.
                "execution_count": 12,
            },
            {
                "cell_type": "code",
                "id": "code-unexecuted",
                "metadata": {},
                "source": "a = 0",
                "execution_count": None,
                "outputs": [],
            },
            {
                "cell_type": "code",
                "id": "code-first",
                "metadata": {},
                "source": "x = 1\nx",
                "execution_count": 1,
                "outputs": [
                    {
                        "output_type": "execute_result",
                        "execution_count": 1,
                        "data": {"text/plain": "1"},
                        "metadata": {},
                    }
                ],
            },
            {
                "cell_type": "code",
                "id": "code-twelve",
                "metadata": {},
                "source": "answer = 42\nprint(answer)",
                "execution_count": 12,
                "outputs": [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": "42\n",
                    }
                ],
            },
        ],
        "metadata": {"language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


@pytest.fixture
def notebook_path():
    with tempfile.TemporaryDirectory() as temp_dir:
        nb_path = Path(temp_dir) / "sample.ipynb"
        nb_path.write_text(json.dumps(_sample_notebook()))

        with (
            patch("jupyter_ai_tools.adapters.notebook.rtc_available", return_value=False),
            patch(
                "jupyter_ai_tools.adapters.notebook.run_lab_command",
                new_callable=AsyncMock,
                return_value={"success": False, "error_code": "no_web_client"},
            ),
            patch("jupyter_ai_tools.utils.get_serverapp") as mock_serverapp,
        ):
            mock_app = MagicMock()
            mock_app.root_dir = temp_dir
            mock_serverapp.return_value = mock_app
            yield str(nb_path)


async def test_read_cell_by_cell_id(notebook_path):
    result = await read_cell(notebook_path, "code-first")

    assert "### Cell 2" in result
    assert "id: code-first" in result
    assert "x = 1" in result
    assert "#### Output" in result


async def test_read_cell_by_execution_count(notebook_path):
    result = await read_cell(notebook_path, execution_count=12)

    assert "### Cell 3" in result
    assert "id: code-twelve" in result
    assert "execution_count: 12" in result
    assert "answer = 42" in result
    assert "#### Output" in result
    assert "42" in result
    assert "# Overview" not in result


async def test_read_cell_respects_include_outputs_false(notebook_path):
    by_id_positional = await read_cell(notebook_path, "code-twelve", False)
    by_exec_count = await read_cell(notebook_path, execution_count=12, include_outputs=False)

    assert "answer = 42" in by_id_positional
    assert "#### Output" not in by_id_positional
    assert by_exec_count == by_id_positional


async def test_read_cell_json_by_execution_count(notebook_path):
    cell, index = await read_cell_json(notebook_path, execution_count=1)

    assert index == 2
    assert cell["id"] == "code-first"
    assert cell["execution_count"] == 1


async def test_read_cell_by_execution_count_zero():
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "id": "zero-cell",
                "metadata": {},
                "source": "z = 0",
                "execution_count": 0,
                "outputs": [],
            }
        ],
        "metadata": {},
    }
    with patch(
        "jupyter_ai_tools.toolkits.notebook.read_notebook_json",
        new=AsyncMock(return_value=nb),
    ):
        cell, index = await read_cell_json("notebook.ipynb", execution_count=0)
        assert index == 0
        assert cell["id"] == "zero-cell"


async def test_read_cell_missing_cell_id_or_execution_count_raises_lookup_error(notebook_path):
    with pytest.raises(LookupError, match="cell_id='missing'"):
        await read_cell(notebook_path, cell_id="missing")

    with pytest.raises(LookupError, match="execution_count=99"):
        await read_cell(notebook_path, execution_count=99)


async def test_read_cell_validates_argument_combinations(notebook_path):
    with pytest.raises(ValueError, match="Either 'cell_id' or 'execution_count' must be provided"):
        await read_cell(notebook_path)

    with pytest.raises(ValueError, match="Specify either 'cell_id' or 'execution_count', not both"):
        await read_cell(notebook_path, cell_id="code-first", execution_count=1)


@pytest.mark.parametrize("bad_count", [-1, True, False])
async def test_read_cell_rejects_invalid_execution_count(notebook_path, bad_count):
    with pytest.raises(ValueError, match="non-negative integer"):
        await read_cell(notebook_path, execution_count=bad_count)


async def test_read_cell_raises_on_duplicate_execution_count():
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "id": "stale-run",
                "metadata": {},
                "source": "old = 1",
                "execution_count": 3,
                "outputs": [],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "source": "new = 2",
                "execution_count": 3,
                "outputs": [],
            },
        ],
        "metadata": {},
    }
    with patch(
        "jupyter_ai_tools.toolkits.notebook.read_notebook_json",
        new=AsyncMock(return_value=nb),
    ):
        with pytest.raises(
            ValueError, match=r"Multiple cells found with execution_count=3:.*stale-run.*index 1"
        ):
            await read_cell("notebook.ipynb", execution_count=3)


async def test_read_cell_uses_live_frontend_model_when_available():
    live_notebook = {
        "cells": [
            {
                "cell_type": "code",
                "id": "live-cell",
                "metadata": {},
                "source": "live_var = 99",
                "execution_count": 7,
                "outputs": [],
            }
        ],
        "metadata": {},
    }
    with (
        patch("jupyter_ai_tools.adapters.notebook.rtc_available", return_value=False),
        patch(
            "jupyter_ai_tools.adapters.notebook.run_lab_command",
            new_callable=AsyncMock,
            return_value={"success": True, "result": {"content": live_notebook}},
        ),
    ):
        result = await read_cell("unsaved.ipynb", execution_count=7)
        assert "live_var = 99" in result
        assert "execution_count: 7" in result
