"""Kiểm thử đầu-cuối web đang chạy (Docker) qua HTTP: mọi API + giao diện. Chỉ dùng thư viện chuẩn.

    python3 scripts/smoke_test_docker.py --url http://localhost:8000 --expect nvidia_api
    --expect: nguồn trích xuất mong đợi cho JD/CV mới (nvidia_api hoặc local_fallback).
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

SAMPLES = Path(__file__).resolve().parent.parent / "web" / "samples"
MAX_EXTRACT_SECONDS = 40  # API bị cắt ở 30 giây + thời gian mã hóa embedding

failures = []


def check(cond, msg):
    print(("  OK   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def call(base, method, path, body=None, files=None, ctype=None):
    data, headers = None, {}
    if files is not None:
        boundary = uuid.uuid4().hex
        parts = []
        for field, (name, content) in files:
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{name}"\r\n'
                         f"Content-Type: application/octet-stream\r\n\r\n".encode() + content + b"\r\n")
        data = b"".join(parts) + f"--{boundary}--\r\n".encode()
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    elif body is not None:
        data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            raw, status, ct = r.read(), r.status, r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        raw, status, ct = e.read(), e.code, e.headers.get("Content-Type", "")
    dt = time.perf_counter() - t0
    out = json.loads(raw) if "json" in ct else raw.decode("utf-8", "replace")
    return status, out, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--expect", choices=["nvidia_api", "local_fallback"], required=True)
    a = ap.parse_args()
    b = a.url.rstrip("/")

    print("[1] Giao diện + health")
    st, html, _ = call(b, "GET", "/")
    check(st == 200 and "<div id=\"root\"" in html, "GET / trả trang React")
    js = re.search(r'/assets/[^"]+\.js', html)
    check(js is not None and call(b, "GET", js.group(0))[0] == 200, "tải được file JS giao diện")
    check(call(b, "GET", "/khong-ton-tai")[0] == 200, "đường dẫn lạ vẫn trả trang (SPA)")
    st, h, _ = call(b, "GET", "/api/health")
    check(st == 200 and h.get("status") == "ok" and h.get("model_version", "").startswith("M5"), f"health ok, mô hình {h.get('model_version')}")

    print("[2] Tạo JD (văn bản, PDF, DOCX) + lỗi đầu vào")
    jd_text = ("Tuyển Data Analyst. Yêu cầu bắt buộc: SQL, Python, Excel, Power BI. Ưu tiên Tableau. "
               f"Tối thiểu 2 năm kinh nghiệm phân tích dữ liệu. Tốt nghiệp đại học. Mã tin {uuid.uuid4().hex[:8]}.")
    jobs = []
    for label, kwargs in [
        ("văn bản", {"body": {"title": "Data Analyst (test)", "description": jd_text}}),
        ("PDF", {"files": [("file", ("jd_backend_java.pdf", (SAMPLES / "jd_backend_java.pdf").read_bytes()))]}),
        ("DOCX", {"files": [("file", ("jd_data_analyst.docx", (SAMPLES / "jd_data_analyst.docx").read_bytes()))]}),
    ]:
        st, j, dt = call(b, "POST", "/api/jobs", **kwargs)
        src = (j.get("extracted") or {}).get("_source") if isinstance(j, dict) else None
        ok_src = src == a.expect or src == "cache"
        check(st == 201 and j.get("requirements"), f"JD {label}: HTTP {st}, {len(j.get('requirements', []))} yêu cầu")
        check(ok_src, f"JD {label}: nguồn trích xuất = {src} (mong đợi {a.expect})")
        check(dt < MAX_EXTRACT_SECONDS, f"JD {label}: {dt:.1f}s (< {MAX_EXTRACT_SECONDS}s)")
        jobs.append(j)
    check(call(b, "POST", "/api/jobs", body={"title": "x", "description": "ngắn"})[0] == 400, "JD quá ngắn → 400")
    check(call(b, "POST", "/api/jobs", files=[("file", ("jd.txt", b"hello world" * 10))])[0] == 415, "JD sai định dạng → 415")

    job = jobs[2]
    jid = job["id"]
    st, lst, _ = call(b, "GET", "/api/jobs")
    check(st == 200 and any(x["id"] == jid for x in lst), "danh sách JD có JD vừa tạo")
    st, jd, _ = call(b, "GET", f"/api/jobs/{jid}")
    check(st == 200 and jd["id"] == jid, "xem chi tiết JD")
    check(call(b, "GET", "/api/jobs/999999")[0] == 404, "JD không tồn tại → 404")

    print("[3] Sửa yêu cầu JD")
    reqs = [{"text": r["text"], "type": r["type"], "is_mandatory": r["is_mandatory"], "weight": r["weight"]} for r in jd["requirements"]]
    reqs.append({"text": "power bi", "type": "skill", "is_mandatory": False, "weight": 1.0})
    st, upd, _ = call(b, "PUT", f"/api/jobs/{jid}/requirements", body={"requirements": reqs, "required_years": 2, "required_degree": "bachelor"})
    check(st == 200, f"PUT requirements → HTTP {st}")

    print("[4] Upload CV (PDF + DOCX) + lỗi đầu vào")
    cv_files = sorted(p for p in SAMPLES.glob("cv_*") if p.suffix in (".pdf", ".docx"))
    times = []
    for p in cv_files:
        st, up, dt = call(b, "POST", f"/api/jobs/{jid}/cvs", files=[("files", (p.name, p.read_bytes()))])
        times.append(dt)
        check(st == 200 and up["uploaded"][0]["status"] == "ok", f"CV {p.name}: HTTP {st}, {dt:.1f}s")
    check(max(times) < MAX_EXTRACT_SECONDS, f"CV chậm nhất {max(times):.1f}s (< {MAX_EXTRACT_SECONDS}s)")
    check(call(b, "POST", f"/api/jobs/{jid}/cvs", files=[("files", ("cv.txt", b"abc" * 100))])[0] == 415, "CV sai định dạng → 415")
    check(call(b, "POST", f"/api/jobs/{jid}/cvs", files=[("files", ("big.pdf", b"0" * (6 * 1024 * 1024)))])[0] == 413, "CV > 5MB → 413")
    st, cvs, _ = call(b, "GET", f"/api/jobs/{jid}/cvs")
    check(st == 200 and len([c for c in cvs if c["status"] == "ok"]) == len(cv_files), f"danh sách CV: {len(cvs)} hồ sơ")

    print("[5] Chấm điểm + xếp hạng + chi tiết")
    st, ev, dt = call(b, "POST", f"/api/jobs/{jid}/evaluate")
    check(st == 200 and ev["evaluated_count"] == len(cv_files), f"chấm {ev.get('evaluated_count')} CV trong {dt:.1f}s")
    st, rk, _ = call(b, "GET", f"/api/jobs/{jid}/ranking")
    items = rk.get("items", []) if isinstance(rk, dict) else []
    scores = [i["final_score"] for i in items]
    check(st == 200 and len(items) == len(cv_files) and scores == sorted(scores, reverse=True), "bảng xếp hạng đủ CV, giảm dần")
    for i in items:
        print(f"       #{i['rank']} {i['file_name']:<28} {i['final_score']:6.1f}  {i['level_label']}")
    check(all(i["level"] in (0, 1, 2) for i in items), "mức phù hợp hợp lệ (0/1/2)")
    st2, ev2, _ = call(b, "POST", f"/api/jobs/{jid}/evaluate")
    check([r["final_score"] for r in ev2["results"]] == [r["final_score"] for r in ev["results"]], "chấm lại cho cùng kết quả")
    st, det, _ = call(b, "GET", f"/api/evaluations/{items[0]['eval_id']}")
    check(st == 200 and det.get("candidate_id") == items[0]["candidate_id"], "xem chi tiết đánh giá")

    print("[6] Xóa CV")
    cid = items[-1]["candidate_id"]
    check(call(b, "DELETE", f"/api/candidates/{cid}")[0] == 200, "xóa CV")
    check(call(b, "DELETE", f"/api/candidates/{cid}")[0] == 404, "xóa lại CV đã xóa → 404")

    print(f"\n{'TẤT CẢ ĐẠT' if not failures else f'{len(failures)} LỖI'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
