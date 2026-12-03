import unittest
from hf_export import map_row, CONFIGS

class ExportTests(unittest.TestCase):
    def test_paired_refs_link_to_same_opaque_ids_as_source_config(self):
        paired={"id":"pairA","split":"test","mode":"paired-digits","task":"match",
                "group":"g","input":{},"target":{},"refs":{"audio":"a","image":"i"}}
        audio={"id":"a","split":"test","mode":"audio","task":"digit","group":"person",
               "input":{},"target":{},"source":{"speaker":"example","file":"0_x_1.wav",
                                              "license":"CC-BY-SA-4.0"}}
        row=map_row("paired_digits",paired)
        ref=map_row("spoken_digits",audio)
        import json
        self.assertEqual(json.loads(row["refs_json"])["audio"]["id"],ref["id"])
        self.assertNotIn("example",ref["source_json"])
        self.assertNotIn("0_x_1.wav",ref["source_json"])
        self.assertNotIn("web_staging",CONFIGS)
