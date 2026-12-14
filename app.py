#!/usr/bin/env python3
"""Simple Flask web interface for the Huffman Compression Tool (huff.py).

Run:
    python app.py
"""
from __future__ import annotations

import base64
import io
import os
import zlib

from flask import Flask, jsonify, render_template, request, send_file

import huff

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB upload limit


def _safe_filename(name: str, fallback: str) -> str:
    base = os.path.basename((name or "").strip())
    return base or fallback


def _decompressed_name(src_name: str) -> str:
    name = _safe_filename(src_name, "restored.out")
    if name.endswith(huff.SUFFIX) and len(name) > len(huff.SUFFIX):
        return name[: -len(huff.SUFFIX)]
    return name + ".out"


def _format_symbol(byte_val: int) -> str:
    if 32 <= byte_val <= 126:
        return repr(chr(byte_val))
    special = {9: r"'\t'", 10: r"'\n'", 13: r"'\r'"}
    return special.get(byte_val, f"0x{byte_val:02X}")


def _build_code_rows(data: bytes, limit: int = 32) -> list[dict]:
    if not data:
        return []
    freqs = huff.build_frequency_table(data)
    codes = huff.build_codes(huff.build_tree(freqs))
    rows = []
    for symbol, freq in freqs.most_common(limit):
        code, length = codes[symbol]
        bits = "(0 bits, single symbol)" if length == 0 else format(code, f"0{length}b")
        rows.append({
            "byte": symbol,
            "label": _format_symbol(symbol),
            "freq": freq,
            "bits": bits,
            "length": length,
        })
    return rows


def _compress_payload(data: bytes, verify: bool = True) -> tuple[bytes, dict]:
    packed = huff.compress_bytes(data)
    verified = (huff.decompress_bytes(packed) == data) if verify else False
    if verify and not verified:
        raise ValueError("verification FAILED: round trip differs from input")

    orig_len = len(data)
    comp_len = len(packed)
    zlib_len = len(zlib.compress(data, 9))
    ratio = huff.compression_ratio(orig_len, comp_len) if orig_len else None
    saved_pct = (1.0 - ratio) * 100.0 if ratio is not None else None
    zlib_ratio = huff.compression_ratio(orig_len, zlib_len) if orig_len else None

    stats = {
        "original_bytes": orig_len,
        "compressed_bytes": comp_len,
        "ratio": round(ratio, 4) if ratio is not None else None,
        "saved_pct": round(saved_pct, 2) if saved_pct is not None else None,
        "zlib_bytes": zlib_len,
        "zlib_ratio": round(zlib_ratio, 4) if zlib_ratio is not None else None,
        "verified": verified,
        "unique_bytes": len(set(data)),
        "codes": _build_code_rows(data),
    }
    return packed, stats


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/compress")
def api_compress():
    verify = request.form.get("verify", "true").lower() != "false"

    if "file" in request.files and request.files["file"].filename:
        uploaded = request.files["file"]
        src_name = _safe_filename(uploaded.filename, "input.bin")
        data = uploaded.read()
    elif "text" in request.form:
        src_name = _safe_filename(request.form.get("filename", "text.txt"), "text.txt")
        data = request.form["text"].encode("utf-8")
    else:
        return jsonify({"error": "Provide a file or text input to compress."}), 400

    try:
        packed, stats = _compress_payload(data, verify=verify)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({
        **stats,
        "source_name": src_name,
        "download_name": src_name + huff.SUFFIX,
        "file_b64": base64.b64encode(packed).decode("ascii"),
    })


@app.post("/api/decompress")
def api_decompress():
    if "file" not in request.files or not request.files["file"].filename:
        return jsonify({"error": "Select a .huf file to decompress."}), 400

    uploaded = request.files["file"]
    src_name = _safe_filename(uploaded.filename, "archive.huf")
    blob = uploaded.read()

    try:
        restored = huff.decompress_bytes(blob)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({
        "source_name": src_name,
        "download_name": _decompressed_name(src_name),
        "compressed_bytes": len(blob),
        "restored_bytes": len(restored),
        "file_b64": base64.b64encode(restored).decode("ascii"),
    })


@app.post("/compress")
def download_compress():
    if "file" not in request.files or not request.files["file"].filename:
        return jsonify({"error": "Provide a file field."}), 400

    uploaded = request.files["file"]
    src_name = _safe_filename(uploaded.filename, "input.bin")
    data = uploaded.read()
    packed, stats = _compress_payload(data, verify=True)

    resp = send_file(
        io.BytesIO(packed),
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name=src_name + huff.SUFFIX,
    )
    resp.headers["X-Original-Bytes"] = str(stats["original_bytes"])
    resp.headers["X-Compressed-Bytes"] = str(stats["compressed_bytes"])
    if stats["ratio"] is not None:
        resp.headers["X-Compression-Ratio"] = str(stats["ratio"])
    return resp


@app.post("/decompress")
def download_decompress():
    if "file" not in request.files or not request.files["file"].filename:
        return jsonify({"error": "Provide a file field."}), 400

    uploaded = request.files["file"]
    src_name = _safe_filename(uploaded.filename, "archive.huf")
    blob = uploaded.read()

    try:
        restored = huff.decompress_bytes(blob)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return send_file(
        io.BytesIO(restored),
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name=_decompressed_name(src_name),
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
