"""FastAPI Endpoint & Static Frontend Verification Suite (`tests/test_api.py`).

Uses FastAPI `TestClient` to verify HTTP 200 responses, real MAL cover URLs,
theme-aware genre chips (`Mecha`, `Isekai`, `Music`), semantic mood re-ranking,
and zero remaining `base44` traces in `static/index.html`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import server  # noqa: E402


class TestMoeMatchFastAPI(unittest.TestCase):
    """End-to-end API and static HTML integrity checks for `server.py` + `static/index.html`."""

    client: TestClient

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls._prev_db = os.environ.get("MOEMATCH_DB_PATH")
        os.environ["MOEMATCH_DB_PATH"] = str(Path(cls._tmp_dir.name) / "nested" / "test_users.db")
        cls._ctx = TestClient(server.app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._ctx.__exit__(None, None, None)
        if cls._prev_db is None:
            os.environ.pop("MOEMATCH_DB_PATH", None)
        else:
            os.environ["MOEMATCH_DB_PATH"] = cls._prev_db
        cls._tmp_dir.cleanup()

    def test_01_index_html_clean_no_base44_and_safeguards_present(self) -> None:
        """`GET /` returns 200 HTML with zero Base44 traces, no fake sample titles, and `no-referrer` guards."""
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/html", resp.headers.get("content-type", ""))

        html_text = resp.text
        self.assertNotIn("base44", html_text.lower())
        self.assertNotIn("Hoshizora Rhapsody", html_text)
        self.assertNotIn("Neon Seraph", html_text)
        self.assertNotIn("After School Skyline", html_text)
        self.assertIn('referrerpolicy="no-referrer"', html_text)
        compact_css = "".join(html_text.split())
        self.assertIn(".search.search-text,.search.search-kbd{display:none;}", compact_css)

    def test_02_bootstrap_real_mal_posters_and_theme_mapped_chips(self) -> None:
        """`GET /api/bootstrap` returns 19,956 catalog stats, valid MAL CDN images, and theme-mapped chips."""
        resp = self.client.get("/api/bootstrap")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        self.assertEqual(data["stats"]["total_titles"], 19_956)
        self.assertEqual(len(data["hero_stage"]), 3)
        self.assertGreaterEqual(len(data["trending"]), 6)
        self.assertEqual(len(data["default_picks"]), 18)
        self.assertEqual(len(data["default_watchlist"]), 3)
        self.assertEqual(len(data["starter_presets"]), 5)
        self.assertEqual(len(data["initial_mood_stack"]), 3)

        for group in (data["hero_stage"], data["trending"], data["default_watchlist"], data["initial_mood_stack"]):
            for item in group:
                self.assertTrue(
                    str(item["image_url"]).startswith("https://cdn.myanimelist.net/images/"),
                    f"Expected real MAL CDN image_url, got: {item.get('image_url')}",
                )

        by_val = {g["value"]: g for g in data["featured_genres"]}
        for theme_chip in ("Mecha", "Isekai", "Music"):
            self.assertIn(theme_chip, by_val)
            self.assertEqual(by_val[theme_chip]["field"], "themes")
            self.assertGreater(by_val[theme_chip]["count"], 100)

    def test_03_instant_search_bilingual_and_fast(self) -> None:
        """`GET /api/search` resolves flagship titles in English and Romaji with real posters."""
        for query, expected_id in [("frieren", 52991), ("steins", 9253), ("bocchi", 47917)]:
            resp = self.client.get("/api/search", params={"q": query, "limit": 8})
            self.assertEqual(resp.status_code, 200)
            payload = resp.json()
            self.assertGreater(len(payload["results"]), 0)
            returned_ids = [r["mal_id"] for r in payload["results"]]
            self.assertIn(expected_id, returned_ids)
            self.assertTrue(str(payload["results"][0]["image_url"]).startswith("https://cdn.myanimelist.net/"))

    def test_04_recommend_single_and_multi_seed_blend(self) -> None:
        """`POST /api/recommend` returns deduplicated hybrid recommendations with explainability & synopses."""
        resp = self.client.post(
            "/api/recommend",
            json={
                "seed_ids": [9253, 1],
                "top_k": 12,
                "quality_weight": 0.22,
                "exclude_same_franchise": True,
                "prefer_entry_point": True,
                "include_nsfw": False,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(len(data["seed_details"]), 2)
        recs = data["recommendations"]
        self.assertEqual(len(recs), 12)
        ids = [r["mal_id"] for r in recs]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(50 <= r["display_match_pct"] <= 99 for r in recs))
        self.assertTrue(all(not r["is_nsfw"] for r in recs))

    def test_05_mood_recommend_re_ranks_genuinely_across_moods(self) -> None:
        """`POST /api/mood-recommend` produces distinct top shelves across contrasting mood combos."""
        cozy = self.client.post(
            "/api/mood-recommend",
            json={"moods": ["Cozy & soft"], "top_k": 10},
        ).json()
        hype = self.client.post(
            "/api/mood-recommend",
            json={"moods": ["Hype me up", "Underdog arc"], "top_k": 10},
        ).json()

        self.assertEqual(len(cozy["mood_stack"]), 3)
        self.assertEqual(len(cozy["recommendations"]), 10)
        self.assertEqual(len(hype["recommendations"]), 10)

        cozy_top5 = {r["mal_id"] for r in cozy["recommendations"][:5]}
        hype_top5 = {r["mal_id"] for r in hype["recommendations"][:5]}
        self.assertNotEqual(cozy_top5, hype_top5)

    def test_06_browse_modes_and_theme_backed_genre_chips(self) -> None:
        """`GET /api/browse` handles trending, new_season, top_rated, and theme chips (`Mecha`, `Isekai`, `Music`)."""
        for mode in ("trending", "new_season", "top_rated"):
            resp = self.client.get("/api/browse", params={"mode": mode, "limit": 8})
            self.assertEqual(resp.status_code, 200)
            items = resp.json()["items"]
            self.assertEqual(len(items), 8)
            self.assertTrue(all(str(x["image_url"]).startswith("https://cdn.myanimelist.net/") for x in items))

        for theme_tok in ("Mecha", "Isekai", "Music"):
            resp = self.client.get("/api/browse", params={"mode": "genre", "value": theme_tok, "limit": 8})
            self.assertEqual(resp.status_code, 200)
            items = resp.json()["items"]
            self.assertEqual(len(items), 8)
            for item in items:
                self.assertIn(theme_tok, item["themes"], f"{item['title']} missing theme {theme_tok}")

        resp_rom = self.client.get("/api/browse", params={"mode": "genre", "value": "Romance", "limit": 8})
        self.assertEqual(resp_rom.status_code, 200)
        for item in resp_rom.json()["items"]:
            self.assertIn("Romance", item["genres"])

    def test_07_random_and_anime_detail_endpoints(self) -> None:
        """`GET /api/random` and `GET /api/anime/{mal_id}` return full acclaimed anime records."""
        r_rand = self.client.get("/api/random")
        self.assertEqual(r_rand.status_code, 200)
        anime = r_rand.json()["anime"]
        self.assertGreaterEqual(anime["score"], 7.55)
        self.assertTrue(str(anime["image_url"]).startswith("https://cdn.myanimelist.net/"))

        r_frieren = self.client.get("/api/anime/52991")
        self.assertEqual(r_frieren.status_code, 200)
        f_data = r_frieren.json()["anime"]
        self.assertEqual(f_data["mal_id"], 52991)
        self.assertEqual(f_data["jp_sub"], "葬送のフリーレン")

        r_404 = self.client.get("/api/anime/999999999")
        self.assertEqual(r_404.status_code, 404)

    def test_08_health_login_aether_logo_and_title_native_artifact(self) -> None:
        """`/api/health`, `/static/aether_lick.jpeg`, `/login`, and `artifacts/title_native.json` work cleanly."""
        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json(), {"status": "ok", "catalog_size": 19_956})

        r_logo = self.client.get("/static/aether_lick.jpeg")
        self.assertEqual(r_logo.status_code, 200)
        self.assertIn("image/jpeg", r_logo.headers.get("content-type", ""))
        self.assertGreater(len(r_logo.content), 10_000)

        r_login = self.client.get("/login")
        self.assertEqual(r_login.status_code, 200)
        self.assertIn("/static/aether_lick.jpeg", r_login.text)
        self.assertIn('id="authModal"', r_login.text)
        self.assertNotIn("base44", r_login.text.lower())

        native_path = PROJECT_ROOT / "artifacts" / "title_native.json"
        self.assertTrue(native_path.exists())
        native_map = json.loads(native_path.read_text(encoding="utf-8"))
        self.assertEqual(native_map.get("52991"), "葬送のフリーレン")

    def test_09_full_sqlite_auth_and_user_state_lifecycle(self) -> None:
        """Register -> /me -> PUT/GET /api/user/state -> logout -> login round-trips cleanly."""
        # 1. Guest starts unauthenticated
        r_guest = self.client.get("/api/auth/me")
        self.assertEqual(r_guest.status_code, 200)
        self.assertFalse(r_guest.json()["authenticated"])
        self.assertEqual(self.client.get("/api/user/state").status_code, 401)

        # 2. Register new account (auto-creates nested DB directory via Safeguard 3)
        r_reg = self.client.post(
            "/api/auth/register",
            json={
                "display_name": "Aether Traveler",
                "email": "aether@example.com",
                "password": "sakura_password_123",
            },
        )
        self.assertEqual(r_reg.status_code, 200)
        reg_body = r_reg.json()
        self.assertTrue(reg_body["authenticated"])
        self.assertEqual(reg_body["user"]["initials"], "AT")
        self.assertIn("moematch_session", r_reg.cookies)

        # Duplicate email rejected cleanly
        r_dup = self.client.post(
            "/api/auth/register",
            json={
                "display_name": "Another",
                "email": "AETHER@example.com",
                "password": "sakura_password_123",
            },
        )
        self.assertEqual(r_dup.status_code, 409)

        # 3. Verify /api/auth/me reflects logged-in user
        r_me = self.client.get("/api/auth/me")
        self.assertEqual(r_me.status_code, 200)
        self.assertTrue(r_me.json()["authenticated"])
        self.assertEqual(r_me.json()["user"]["email"], "aether@example.com")

        # 4. Persist & reload Watchlist + Weekly Recap + Mood History via /api/user/state
        sample_state = {
            "watchlist": [{"mal_id": 52991, "title": "Frieren", "watched_eps": 12, "total_eps": 28, "progress": 43}],
            "recap": {"hours": 6.4, "episodes": 16, "streak": 7, "bars": [40, 50, 60, 70, 80, 90, 95]},
            "mood_history": ["Cozy & soft + Slow burn"],
        }
        r_put = self.client.put("/api/user/state", json=sample_state)
        self.assertEqual(r_put.status_code, 200)
        self.assertTrue(r_put.json()["ok"])

        r_get = self.client.get("/api/user/state")
        self.assertEqual(r_get.status_code, 200)
        saved = r_get.json()
        self.assertTrue(saved["has_saved_state"])
        self.assertEqual(saved["watchlist"][0]["mal_id"], 52991)
        self.assertEqual(saved["mood_history"], ["Cozy & soft + Slow burn"])

        # 5. Logout clears session cookie
        r_out = self.client.post("/api/auth/logout")
        self.assertEqual(r_out.status_code, 200)
        self.assertFalse(self.client.get("/api/auth/me").json()["authenticated"])
        self.assertEqual(self.client.get("/api/user/state").status_code, 401)

        # 6. Wrong password rejected; valid login restores persisted user state
        r_bad = self.client.post(
            "/api/auth/login",
            json={"email": "aether@example.com", "password": "wrong_password"},
        )
        self.assertEqual(r_bad.status_code, 401)

        r_in = self.client.post(
            "/api/auth/login",
            json={"email": "aether@example.com", "password": "sakura_password_123"},
        )
        self.assertEqual(r_in.status_code, 200)
        self.assertTrue(r_in.json()["authenticated"])
        r_reloaded = self.client.get("/api/user/state")
        self.assertEqual(r_reloaded.status_code, 200)
        self.assertEqual(r_reloaded.json()["watchlist"][0]["watched_eps"], 12)


if __name__ == "__main__":
    print("=" * 92)
    print("RUNNING MOEMATCH FASTAPI & STATIC FRONTEND SUITE (`tests/test_api.py`)")
    print("=" * 92)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestMoeMatchFastAPI)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print(f"\nALL {result.testsRun} FASTAPI & STATIC FRONTEND CHECKS PASSED.")
