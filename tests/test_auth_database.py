import sqlite3
import tempfile
import unittest
from pathlib import Path

import database


class AuthenticationDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.original_database_path = database.DATABASE_PATH
        database.DATABASE_PATH = Path(self.temporary_directory.name) / "test.db"
        database.initialize_database()

    def tearDown(self):
        database.DATABASE_PATH = self.original_database_path
        self.temporary_directory.cleanup()

    def test_user_has_unique_id_and_optional_age(self):
        user_id = database.create_user("Ada Patient", "ada@example.com", "bcrypt-hash", 42)

        user = database.get_user_by_email("ADA@example.com")
        self.assertEqual(user["id"], user_id)
        self.assertEqual(user["age"], 42)

        second_user_id = database.create_user("Grace Patient", "grace@example.com", "bcrypt-hash")
        self.assertIsNone(database.get_user_by_id(second_user_id)["age"])

    def test_email_is_unique_without_case_sensitivity(self):
        database.create_user("Ada Patient", "ada@example.com", "bcrypt-hash")

        with self.assertRaises(sqlite3.IntegrityError):
            database.create_user("Another Patient", "ADA@example.com", "bcrypt-hash")

    def test_session_authenticates_only_while_token_exists(self):
        user_id = database.create_user("Ada Patient", "ada@example.com", "bcrypt-hash")
        token = database.create_session(user_id)

        self.assertEqual(database.get_authenticated_user(token)["user_id"], user_id)
        database.delete_session(token)
        self.assertIsNone(database.get_authenticated_user(token))

    def test_assessment_reads_and_deletes_are_scoped_to_owner(self):
        owner_id = database.create_user("Ada Patient", "ada@example.com", "bcrypt-hash")
        other_id = database.create_user("Grace Patient", "grace@example.com", "bcrypt-hash")
        assessment_id = database.save_assessment(
            owner_id,
            {"age": 42},
            {"class": 0},
            "model-v1",
        )

        self.assertEqual(len(database.get_assessments(owner_id)), 1)
        self.assertIsNone(database.get_assessment(other_id, assessment_id))
        self.assertFalse(database.delete_assessment(other_id, assessment_id))
        self.assertIsNotNone(database.get_assessment(owner_id, assessment_id))


if __name__ == "__main__":
    unittest.main()
