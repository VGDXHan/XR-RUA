TOOLS = [
    {"type": "function", "function": {
        "name": "python",
        "description": ("Run Python code in your persistent session (`robot`, `np` and `math` are defined; "
                        "variables stay between calls). Returns what the code printed, the value of a final "
                        "expression, and any error. Pictures from robot.look() follow the result."),
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "Python code to run."}},
            "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": ("End the episode now; the scene is judged as it is. Call it when the instruction is carried "
                        "out, or when nothing you can still do would help."),
        "parameters": {"type": "object", "properties": {
            "status": {"type": "string", "enum": ["done", "no_budget", "stuck", "keep_partial"],
                       "description": ("done: the instruction is carried out; no_budget: what is left cannot cover "
                                       "another attempt; stuck: no way forward; keep_partial: more attempts would "
                                       "risk the partial result.")},
            "summary": {"type": "string", "description": "What was achieved and what is missing."}},
            "required": ["status", "summary"]}}},
]
