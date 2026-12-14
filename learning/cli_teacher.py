"""Use a locally authenticated GPT CLI as an image-to-action transport."""
import json
from pathlib import Path
import subprocess
import tempfile

from .schema import TASK, TOOLS, user_text
from .policy import rgb_image


class CLITeacher:
    def __init__(self, model):
        self.model = model
        self.transport = "codex-cli"

    def act(self, rgb, observation, history):
        with tempfile.TemporaryDirectory(prefix="station-gpt-") as work:
            frame = Path(work) / "camera.png"
            rgb_image(rgb).save(frame)
            prompt = "\n".join([TASK, json.dumps(TOOLS), user_text(observation, history),
                "Return only one JSON object with keys name and arguments. Your next robot "
                "command will be executed by the simulator. Use only the supplied camera and "
                "sensors. Do not invoke other tools, inspect files, or describe the action."])
            command = ["codex", "exec", "--skip-git-repo-check", "--ephemeral",
                       "--ignore-user-config", "-s","read-only","-C",work, "-m",self.model,
                       "-c",'model_reasoning_effort="low"', "--json", "-i",str(frame), "-"]
            result = subprocess.run(command,input=prompt,text=True,stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE,timeout=120,cwd=work)
            if result.returncode:
                raise RuntimeError("GPT CLI returned exit "+str(result.returncode)+": "+result.stderr[-700:])
            messages = []
            for data in result.stdout.splitlines():
                event = json.loads(data)
                if event["type"] in {"item.started","item.completed"}:
                    item = event.get("item",{})
                    if item.get("type") not in {"agent_message","reasoning"}:
                        raise RuntimeError("teacher invoked an external tool")
                    if item.get("type") == "agent_message" and event["type"] == "item.completed":
                        messages.append(item["text"])
                if event["type"] in {"turn.failed","error"}:
                    raise RuntimeError("GPT CLI inference failed")
            if len(messages) != 1:
                raise ValueError("expected a single GPT answer")
            return json.loads(messages[0])
