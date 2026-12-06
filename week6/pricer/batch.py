import os
from google import genai
from google.genai import types
from dotenv import load_dotenv
from pathlib import Path
import json
import pickle
from tqdm.notebook import tqdm

load_dotenv(override=True)
gemini = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

MODEL = "gemini-2.5-flash-lite"
BATCHES_FOLDER = "batches"
OUTPUT_FOLDER = "output"
state = Path("batches.pkl")

SYSTEM_PROMPT = """Create a concise description of a product. Respond only in this format. Do not include part numbers.
Title: Rewritten short precise title
Category: eg Electronics
Brand: Brand name
Description: 1 sentence description
Details: 1 sentence on features"""


class Batch:
    BATCH_SIZE = 1_000

    batches = []

    def __init__(self, items, start, end, lite):
        self.items = items
        self.start = start
        self.end = end
        self.filename = f"{start}_{end}.jsonl"
        self.file_id = None
        self.batch_id = None
        self.output_file_id = None
        self.done = False
        folder = Path("lite") if lite else Path("full")
        self.batches = folder / BATCHES_FOLDER
        self.output = folder / OUTPUT_FOLDER
        self.batches.mkdir(parents=True, exist_ok=True)
        self.output.mkdir(parents=True, exist_ok=True)

    def make_jsonl(self, item):
        request = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": f"{SYSTEM_PROMPT}\n\nProduct:\n{item.full}",
                        }
                    ],
                }
            ],
        }
        return json.dumps({"key": str(item.id), "request": request})

    def make_file(self):
        batch_file = self.batches / self.filename
        with batch_file.open("w", encoding="utf-8") as f:
            for item in self.items[self.start : self.end]:
                f.write(self.make_jsonl(item))
                f.write("\n")

    def send_file(self):
        batch_file = self.batches / self.filename
        response = gemini.files.upload(
            file=str(batch_file),
            config=types.UploadFileConfig(
                display_name=self.filename,
                mime_type="jsonl",
            ),
        )
        self.file_id = response.name

    def submit_batch(self):
        response = gemini.batches.create(
            model=MODEL,
            src=self.file_id,
            config={"display_name": self.filename},
        )
        self.batch_id = response.name

    def is_ready(self):
        response = gemini.batches.get(name=self.batch_id)
        completed_states = {
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED",
        }
        status = response.state.name
        if status in completed_states and status != "JOB_STATE_SUCCEEDED":
            raise RuntimeError(f"Gemini batch {self.batch_id} ended with state {status}: {response.error}")
        if status == "JOB_STATE_SUCCEEDED":
            self.output_file_id = response.dest.file_name
        return status == "JOB_STATE_SUCCEEDED"

    def fetch_output(self):
        output_file = str(self.output / self.filename)
        response = gemini.files.download(file=self.output_file_id)
        Path(output_file).write_bytes(response)

    def apply_output(self):
        output_file = str(self.output / self.filename)
        with open(output_file, "r", encoding="utf-8") as f:
            for line in f:
                json_line = json.loads(line)
                item_id = int(json_line["key"])
                if "response" in json_line:
                    self.items[item_id].summary = (
                        json_line["response"]["candidates"][0]["content"]["parts"][0]["text"]
                    )
                else:
                    raise RuntimeError(
                        f"Gemini returned an error for item {item_id}: {json_line.get('status')}"
                    )
        self.done = True

    @classmethod
    def create(cls, items, lite):
        for start in range(0, len(items), cls.BATCH_SIZE):
            end = min(start + cls.BATCH_SIZE, len(items))
            batch = Batch(items, start, end, lite)
            cls.batches.append(batch)
        print(f"Created {len(cls.batches)} batches")

    @classmethod
    def run(cls):
        for batch in tqdm(cls.batches):
            batch.make_file()
            batch.send_file()
            batch.submit_batch()
        print(f"Submitted {len(cls.batches)} batches")

    @classmethod
    def fetch(cls):
        for batch in tqdm(cls.batches):
            if not batch.done:
                if batch.is_ready():
                    batch.fetch_output()
                    batch.apply_output()
        finished = [batch for batch in cls.batches if batch.done]
        print(f"Finished {len(finished)} of {len(cls.batches)} batches")

    @classmethod
    def save(cls):
        items = cls.batches[0].items
        for batch in cls.batches:
            batch.items = None
        with state.open("wb", encoding="utf-8") as f:
            pickle.dump(cls.batches, f)
        for batch in cls.batches:
            batch.items = items
        print(f"Saved {len(cls.batches)} batches")

    @classmethod
    def load(cls, items):
        with state.open("rb", encoding="utf-8") as f:
            cls.batches = pickle.load(f)
        for batch in cls.batches:
            batch.items = items
        print(f"Loaded {len(cls.batches)} batches")
