import unittest

from app.rooms import Peer, RoomManager


class RoomTests(unittest.TestCase):
    def setUp(self):
        self.now = [0.0]
        self.rm = RoomManager(max_rooms=20, idle_ttl_s=300.0, clock=lambda: self.now[0])

    def test_create_generates_random_code_and_lists_room(self):
        r1 = self.rm.create()
        r2 = self.rm.create()
        self.assertIsNotNone(r1)
        self.assertIsNotNone(r2)
        self.assertNotEqual(r1.code, r2.code)
        self.assertEqual(len(r1.code), 6)
        codes = {r["code"] for r in self.rm.list_rooms()}
        self.assertEqual(codes, {r1.code, r2.code})

    def test_two_different_languages_can_join(self):
        room = self.rm.create()
        a, b = Peer(None, "vi", "cid-1"), Peer(None, "ja", "cid-2")
        res_a = self.rm.join(room.code, a)
        self.assertTrue(res_a.ok)
        self.assertIsNone(res_a.replaced)
        res_b = self.rm.join(room.code, b)
        self.assertTrue(res_b.ok)
        self.assertIsNone(res_b.replaced)
        self.assertIs(res_a.room, res_b.room)
        self.assertIs(room.other(a), b)

    def test_same_client_id_replaces_old_connection(self):
        room = self.rm.create()
        old_peer = Peer(None, "vi", "same-cid")
        new_peer = Peer(None, "vi", "same-cid")
        self.assertTrue(self.rm.join(room.code, old_peer).ok)
        res = self.rm.join(room.code, new_peer)
        self.assertTrue(res.ok)
        self.assertIs(res.replaced, old_peer)
        self.assertEqual(room.peers, [new_peer])

    def test_different_client_id_same_language_is_rejected_without_kicking_old(self):
        room = self.rm.create()
        first = Peer(None, "vi", "cid-a")
        second = Peer(None, "vi", "cid-b")
        anon1 = Peer(None, "vi", "")
        self.assertTrue(self.rm.join(room.code, first).ok)

        res_diff = self.rm.join(room.code, second)
        self.assertFalse(res_diff.ok)
        self.assertEqual(res_diff.error, "lang_taken")
        self.assertEqual(room.peers, [first])

        res_anon = self.rm.join(room.code, anon1)
        self.assertFalse(res_anon.ok)
        self.assertEqual(res_anon.error, "lang_taken")
        self.assertEqual(room.peers, [first])

    def test_old_connection_leaving_does_not_drop_new_one(self):
        room = self.rm.create()
        old_peer = Peer(None, "vi", "same-cid")
        new_peer = Peer(None, "vi", "same-cid")
        self.rm.join(room.code, old_peer)
        self.rm.join(room.code, new_peer)
        self.assertFalse(self.rm.leave(room, old_peer))
        self.assertEqual(room.peers, [new_peer])

    def test_empty_room_is_removed_and_history_is_capped(self):
        room = self.rm.create()
        a = Peer(None, "vi", "cid-a")
        self.assertTrue(self.rm.join(room.code, a).ok)
        for i in range(10):
            room.remember(str(i))
        self.assertEqual(room.context(), ["4", "5", "6", "7", "8", "9"])
        self.assertIs(self.rm.get(room.code), room)
        self.assertTrue(self.rm.leave(room, a))
        self.assertIsNone(self.rm.get(room.code))

    def test_max_rooms_limit_enforced(self):
        rm = RoomManager(max_rooms=2, idle_ttl_s=300.0, clock=lambda: self.now[0])
        r1 = rm.create()
        r2 = rm.create()
        r3 = rm.create()
        self.assertIsNotNone(r1)
        self.assertIsNotNone(r2)
        self.assertIsNone(r3)

    def test_idle_created_room_expires_after_5_minutes_while_active_stays(self):
        idle_room = self.rm.create()
        active_room = self.rm.create()
        self.assertTrue(self.rm.join(active_room.code, Peer(None, "vi", "cid-1")).ok)

        self.now[0] = 299.0
        self.assertIsNotNone(self.rm.get(idle_room.code))

        self.now[0] = 300.0
        self.assertIsNone(self.rm.get(idle_room.code))
        self.assertIsNotNone(self.rm.get(active_room.code))


if __name__ == "__main__":
    unittest.main()
