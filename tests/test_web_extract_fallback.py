"""API NVIDIA lỗi hoặc thiếu khóa thì web vẫn trích xuất bằng bộ luật cục bộ, không ném lỗi, không gọi lại API liên tục."""
from web.backend import extractor_service as es

JD = "Tuyển Data Analyst. Yêu cầu: thành thạo SQL, Python, Excel, Power BI. Tối thiểu 2 năm kinh nghiệm. Tốt nghiệp đại học."


def test_missing_key_falls_back(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("API_NVIDIA", raising=False)
    monkeypatch.delenv("WEB_DISABLE_API", raising=False)
    monkeypatch.setattr(es, "_get_caches", lambda: ({}, {}))
    ent, src = es.extract_entities("jd", JD)
    assert src == "local_fallback" and "sql" in ent["must_have_skills"] + ent["nice_to_have_skills"]


def test_api_error_falls_back_then_pauses_api(monkeypatch):
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise ConnectionError("network down")

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.delenv("WEB_DISABLE_API", raising=False)
    monkeypatch.setattr(es, "_get_caches", lambda: ({}, {}))
    monkeypatch.setattr(es, "_api_down_until", 0.0)
    monkeypatch.setattr(es, "extract_many", boom)
    assert es.extract_entities("jd", JD)[1] == "local_fallback"
    assert es.extract_entities("cv", "Kinh nghiệm 3 năm Python, SQL tại công ty ABC. Cử nhân CNTT.")[1] == "local_fallback"
    assert len(calls) == 1  # lần 2 nằm trong thời gian tạm dừng API nên không gọi lại


def test_slow_api_is_cut_at_timeout(monkeypatch):
    import time

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.delenv("WEB_DISABLE_API", raising=False)
    monkeypatch.setattr(es, "_get_caches", lambda: ({}, {}))
    monkeypatch.setattr(es, "_api_down_until", 0.0)
    monkeypatch.setattr(es, "API_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(es, "extract_many", lambda *a, **k: time.sleep(2))
    t0 = time.perf_counter()
    assert es.extract_entities("jd", JD)[1] == "local_fallback"
    assert time.perf_counter() - t0 < 1.5  # không chờ hết 2 giây của API
