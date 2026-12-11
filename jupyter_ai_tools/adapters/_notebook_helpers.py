from typing import Any, Dict, List, Optional

import nbformat

NEW_CELL = {
    "code": nbformat.v4.new_code_cell,
    "markdown": nbformat.v4.new_markdown_cell,
    "raw": nbformat.v4.new_raw_cell,
}


def read_notebook_file(file_path: str):
    with open(file_path, "r", encoding="utf-8") as f:
        return nbformat.read(f, as_version=nbformat.NO_CONVERT)


def write_notebook_file(file_path: str, notebook) -> None:
    with open(file_path, "w", encoding="utf-8") as f:
        nbformat.write(notebook, f)


def get_cell_index_from_id_json(notebook_json, cell_id: str) -> Optional[int]:
    """Get cell index from cell_id by notebook json dict."""
    for i, cell in enumerate(notebook_json["cells"]):
        if "id" in cell and cell["id"] == cell_id:
            return i
    return None


def get_cell_index_from_execution_count_json(
    notebook_json: Dict[str, Any], execution_count: int
) -> Optional[int]:
    """Get cell index from execution_count for a code cell in notebook json dict."""
    cells = notebook_json["cells"]
    matches: List[int] = []
    for i, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        count = cell.get("execution_count")
        if isinstance(count, int) and not isinstance(count, bool) and count == execution_count:
            matches.append(i)

    if not matches:
        return None
    if len(matches) > 1:
        details = ", ".join(
            f"index {i} (cell_id={cells[i]['id']!r})" if "id" in cells[i] else f"index {i}"
            for i in matches
        )
        raise ValueError(
            f"Multiple cells found with {execution_count=}: {details}. Specify cell_id instead."
        )
    return matches[0]


def get_cell_index_from_id_nbformat(notebook, cell_id: str) -> Optional[int]:
    """Get cell index from cell_id using nbformat interface."""
    for i, cell in enumerate(notebook.cells):
        if hasattr(cell, "id") and cell.id == cell_id:
            return i
        elif hasattr(cell, "metadata") and cell.metadata.get("id") == cell_id:
            return i
    return None


def determine_insert_index(cells_count: int, cell_index: Optional[int], add_above: bool) -> int:
    """Determine the index where a new cell should be inserted."""
    if cell_index is None:
        insert_index = cells_count
    else:
        if not (0 <= cell_index < cells_count):
            cell_index = max(0, min(cell_index, cells_count))
        insert_index = cell_index if add_above else cell_index + 1
    return insert_index


def clean_text(text) -> Optional[str]:
    """Clean and format text output."""
    if text is None:
        return None
    if isinstance(text, list):
        return "".join(str(item) for item in text)
    return str(text)


def process_notebook_output(output_data: Dict[str, Any]) -> Dict[str, Any]:
    """Process a Jupyter notebook cell output into a standardized format."""
    output_type = output_data.get("output_type")

    if output_type == "stream":
        return {"output_type": output_type, "text": clean_text(output_data.get("text", ""))}

    elif output_type in ["execute_result", "display_data"]:
        data = output_data.get("data", {})
        return {
            "output_type": output_type,
            "text": clean_text(data.get("text/plain")),
            "image": extract_image_data(data) if data else None,
        }

    elif output_type == "error":
        ename = output_data.get("ename", "")
        evalue = output_data.get("evalue", "")
        traceback = "\n".join(output_data.get("traceback", []))
        error_text = f"{ename}: {evalue}\n{traceback}"
        return {"output_type": output_type, "text": clean_text(error_text)}

    return output_data


def extract_image_data(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Extract image data from notebook output data."""
    for mime_type in ["image/png", "image/jpeg", "image/jpg", "image/gif", "image/svg+xml"]:
        if mime_type in data:
            return {"mime_type": mime_type, "data": data[mime_type]}
    return None
