"""All seven endpoints respond, log to the (fake) data layer, and report health."""

SEQ = [2, 4, 5, 3, 3, 5, 4, 2]


def test_encoder_endpoint_logs_hash_not_input(client):
    r = client.post("/encoder/classify", json={"sequence": SEQ})
    assert r.status_code == 200
    d = r.json()
    assert d["logged"] is True and d["latency_ms"] > 0 and len(d["input_sha256"]) == 64
    assert len(d["attention"]) == 2 and len(d["attention"][0]) == 2
    row = client.store["inferences"][-1]
    assert row["model"] == "encoder" and row["input_sha256"] == d["input_sha256"]
    assert "sequence" not in row and "input" not in row


def test_decoder_endpoint(client):
    d = client.post("/decoder/generate", json={"prefix": [2, 4, 5, 3], "total_len": 8}).json()
    assert len(d["tokens"]) == 8 and d["tokens"][:4] == [2, 4, 5, 3] and len(d["generated"]) == 4


def test_encdec_endpoint(client):
    d = client.post("/encdec/transduce", json={"sequence": SEQ}).json()
    assert len(d["output"]) == 8 and len(d["cross_attention"]) == 2


def test_compare_logs_one_row_per_model(client):
    d = client.post("/compare", json={"sequence": SEQ}).json()
    assert {r["model"] for r in client.store["inferences"]} == {"encoder", "decoder", "encdec"}
    assert d["total_server_ms"] > 0


def test_benchmarks_refreshes_view(client):
    client.post("/encoder/classify", json={"sequence": SEQ})
    d = client.get("/benchmarks").json()
    assert d["refreshed"] is True and d["rows"] and client.store["refreshes"] == 1


def test_healthz_reports_models_and_data_client(client):
    d = client.get("/healthz").json()
    assert d == {"status": "ok", "model_loader": True, "data_client": True,
                 "models": {"encoder": True, "decoder": True, "encdec": True}}


def test_version(client):
    assert "torch_version" in client.get("/version").json()


def test_input_validation(client):
    assert client.post("/encoder/classify", json={"sequence": [1, 9]}).status_code == 422
    assert client.post("/decoder/generate", json={"prefix": [1, 2, 3], "total_len": 3}).status_code == 422
    assert client.post("/encdec/transduce", json={"sequence": [1]}).status_code == 422


def test_pe_ablation_flag_is_honored(client):
    on = client.post("/encoder/classify", json={"sequence": SEQ}).json()
    off = client.post("/encoder/classify", json={"sequence": SEQ, "use_positional_encoding": False}).json()
    rot = client.post("/encoder/classify",
                      json={"sequence": SEQ[1:] + SEQ[:1], "use_positional_encoding": False}).json()
    assert off["positional_encoding"] is False and on["probs"] != off["probs"]
    assert abs(off["probs"][1] - rot["probs"][1]) < 1e-5
