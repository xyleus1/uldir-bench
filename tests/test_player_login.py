import unittest
from unittest.mock import patch

from world.player_login import locate, login


def rows(lines):
    return [dict(level="5", text=w, block_num="1", par_num="1", line_num=str(i),
                 left=str(n * 40), top=str(i * 30), width="30", height="12")
            for i, line in enumerate(lines) for n, w in enumerate(line.split())]


class PlayerLoginTests(unittest.TestCase):
    def test_requires_unique_ordinary_character_on_select_screen(self):
        self.assertIsNone(locate(rows(["Justwaitm", "Justwaitm"]), "Justwaitm"))
        self.assertIsNone(locate(rows(["Justwaitmalt"]), "Justwaitm"))
        self.assertEqual(locate(rows(["Enter World"]), "Enter World"), (35, 6))

    def test_secret_enters_only_the_identified_login_form(self):
        frames = [rows(["Password"]), rows(["Account Name", "Password"]), rows(["Justwaitm", "Enter World"])]
        with (patch("world.player_login.screen", side_effect=frames), patch("world.player_login.time.sleep"),
              patch("world.player_login.input_command") as send):
            login(dict(account="a@example.test", password="hidden", character="Justwaitm"))
        typed = [(c.args, c.kwargs.get("data")) for c in send.call_args_list if c.args[0] == "type"]
        self.assertEqual([d for _, d in typed], [b"a@example.test", b"hidden"])
        self.assertTrue(all(a[-2:] == ("--file", "-") for a, _ in typed))

    def test_single_character_account_uses_selection_when_ocr_transliterates(self):
        with (patch("world.player_login.screen", return_value=rows(["Lorgok", "Enter World"])),
              patch("world.player_login.click") as click):
            login(dict(account="a@example.test", password="hidden", character="Lørgok", sole_character=True))
            click.assert_called_once_with((35, 36))
