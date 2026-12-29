import unittest

from x1_rua import prompts, skills


class PromptTests(unittest.TestCase):
    def test_station_prompt_discloses_only_selected_handbooks(self):
        session = prompts.Prompts(station=True)
        plain, version = session.system, session.version
        self.assertEqual([t["function"]["name"] for t in session.tools],
                         ["python", "finish", "skill"])
        self.assertNotRegex(plain, r"robot\.(state|things)\b")
        self.assertNotIn("robot.bind(", plain)
        self.assertNotRegex(plain, r"robot\.(wait|place)\(")
        self.assertIn("contact=False", plain)
        self.assertNotIn("robot.ask(", plain)
        self.assertIn("逻辑计算与分支判断直接在同一次 python 中用 np、math 完成并执行", plain)
        self.assertIn("不要使用 print", plain)
        self.assertNotIn("正文用一句话", plain)
        self.assertIn(".last_pickup_center", plain)
        self.assertIn("target 用物体的真实名称，不能用变量名代替", plain)
        python = session.tools[0]["function"]["parameters"]
        self.assertEqual(set(python["properties"]), {"code", "views", "monitor"})
        self.assertIn("首行用一行 # 注释", python["properties"]["code"]["description"])
        self.assertIn("仅在用户明确要求或物体有明确的抓取方向约束时指定 pitch、yaw", plain)
        self.assertNotIn("仅重抓", plain)
        self.assertNotIn("robot.note", plain)
        self.assertNotRegex(plain, r"robot\.(pour|shake)|回放|cocktail")
        catalog = skills.catalog()
        names = session.tools[2]["function"]["parameters"]["properties"]["names"]
        self.assertEqual(names["items"]["enum"], list(catalog))
        for name, skill in catalog.items():
            self.assertIn(f"{name} | {skill.name} | {skill.description}", plain)
            self.assertNotIn(skill.body, plain)
            session.active_skills = (name,)
            session.reload()
            self.assertTrue(session.system.startswith(f"{plain}\n\n# 已读 Skill · {name}\n\n{skill.body}"))
            self.assertNotEqual(session.version, version)
        session.active_skills = tuple(catalog)
        session.reload()
        for call in ("robot.pour(arm, into, *, seconds=None, ml=None, level=None)", "robot.shake(arm, name, *, wait=True)"):
            self.assertEqual(session.system.count(call), 1)


    def test_driver_independent_contract(self):
        a, b = prompts.Prompts(), prompts.Prompts(simulated=True)
        self.assertEqual(a.system, b.system)
        self.assertEqual(a.tools, b.tools)
        self.assertEqual(a.tools[1]["function"]["parameters"]["required"], ["summary"])
        self.assertEqual(set(a.tools[2]["function"]["parameters"]["properties"]), {"names", "files"})
        with self.assertRaises(ValueError):
            prompts.Prompts(False)
