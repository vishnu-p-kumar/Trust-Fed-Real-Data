import asyncio
from fastapi.testclient import TestClient
from api import main as api_main

async def idle():
    while True: await asyncio.sleep(60)

def test_admin_creates_client_and_client_has_isolated_session(tmp_path,monkeypatch):
    monkeypatch.setenv("SMARTGRID_SESSION_SECRET","x"*48)
    monkeypatch.setenv("SMARTGRID_COOKIE_SECURE","0")
    monkeypatch.setenv("TRUSTFED_DB_PATH",str(tmp_path/"api_clients.sqlite3"))
    monkeypatch.setattr(api_main.runtime,"bootstrap",lambda:None)
    monkeypatch.setattr(api_main.runtime,"send_telegram_status",lambda *a,**k:{"status":"skipped"})
    monkeypatch.setattr(api_main.runtime,"simulation_loop",idle)
    with TestClient(api_main.app) as admin:
        monkeypatch.setattr(api_main,"_require_role",lambda req,role:{"role":role})
        created=admin.post("/api/clients",json={"organization":"North Utility","name":"Client Admin",
          "email":"north@example.com","username":"north","password":"StrongPass12345","region":"Karnataka","location":"Bengaluru"})
        assert created.status_code==200,created.text
        client=created.json()["client"]
        monkeypatch.undo()
        # Restore test-only startup stubs and authenticate through the real client login.
        monkeypatch.setenv("SMARTGRID_SESSION_SECRET","x"*48)
        monkeypatch.setenv("SMARTGRID_COOKIE_SECURE","0")
        monkeypatch.setenv("TRUSTFED_DB_PATH",str(tmp_path/"api_clients.sqlite3"))
        monkeypatch.setattr(api_main.runtime,"bootstrap",lambda:None)
        monkeypatch.setattr(api_main.runtime,"send_telegram_status",lambda *a,**k:{"status":"skipped"})
        monkeypatch.setattr(api_main.runtime,"simulation_loop",idle)
        login=admin.post("/client/auth/login",json={"identifier":"north","password":"StrongPass12345"})
        assert login.status_code==200,login.text
        profile=admin.get("/api/client/me")
        assert profile.status_code==200,profile.text
        assert profile.json()["client"]["client_id"]==client["client_id"]
        assert admin.get("/api/clients").status_code==403


def test_admin_can_list_collecting_federated_rounds(monkeypatch):
    monkeypatch.setenv("SMARTGRID_SESSION_SECRET","x"*48)
    monkeypatch.setattr(api_main.runtime,"bootstrap",lambda:None)
    monkeypatch.setattr(api_main.runtime,"send_telegram_status",lambda *a,**k:{"status":"skipped"})
    monkeypatch.setattr(api_main.runtime,"simulation_loop",idle)
    expected=[{"round_id":"R-OPEN-123","model_version":2,"created_at":1.0}]
    monkeypatch.setattr(api_main.tenant_platform,"list_collecting_rounds",lambda:expected)
    monkeypatch.setattr(api_main,"_require_role",lambda request,role:{"role":role})
    with TestClient(api_main.app) as admin:
        response=admin.get("/api/admin/federated/rounds")
    assert response.status_code==200
    assert response.json()["rounds"]==expected

def test_admin_can_delete_client(monkeypatch,tmp_path):
    monkeypatch.setenv("TRUSTFED_DB_PATH",str(tmp_path/"delete_client.sqlite3"))
    monkeypatch.setattr(api_main.runtime,"bootstrap",lambda:None)
    monkeypatch.setattr(api_main.runtime,"send_telegram_status",lambda *a,**k:{"status":"skipped"})
    monkeypatch.setattr(api_main.runtime,"simulation_loop",idle)
    api_main.tenant_platform.init_db()
    client=api_main.tenant_platform.create_client(organization="Delete Utility",name="Admin",
        email="delete@example.com",username="delete-client",password="StrongPassword123")
    monkeypatch.setattr(api_main,"_require_role",lambda request,role:{"id":"admin-test","role":role})
    with TestClient(api_main.app) as admin:
        response=admin.delete(f"/api/clients/{client['client_id']}")
        missing=admin.delete(f"/api/clients/{client['client_id']}")
    assert response.status_code==200 and response.json()["deleted"] is True
    assert missing.status_code==404
