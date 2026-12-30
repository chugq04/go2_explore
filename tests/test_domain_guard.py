import unittest,tempfile
from pathlib import Path
from mapping.domain_guard import mapper_domains,reserve

class DomainGuardTests(unittest.TestCase):
    def test_orphan_and_concurrent_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pid=root/'123';pid.mkdir()
            (pid/'cmdline').write_bytes(b'/workspace/fastlio_mapping\0--ros-args\0')
            (pid/'environ').write_bytes(b'ROS_DOMAIN_ID=91\0')
            busy=mapper_domains(root);self.assertEqual(busy,{91:'123'})
            d,first=reserve(root,None,busy)
            with first:
                self.assertEqual(d,92)
                other,second=reserve(root,None,busy)
                with second:self.assertEqual(other,93)
                with self.assertRaises(RuntimeError):reserve(root,'92',busy)
            with self.assertRaises(RuntimeError):reserve(root,'91',busy)
            d,free=reserve(root,'92',busy)
            with free:self.assertEqual(d,92)
    def test_invalid_domain(self):
        for value in ('abc','233','-1'):
            with self.assertRaises(ValueError):reserve(Path('.'),value,{})
