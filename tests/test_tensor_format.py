"""Mixed-precision containers must preserve the exact signed weight bytes."""
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'requires NumPy from the training environment')
class TensorFormatTests(unittest.TestCase):
    def test_raw_and_compressed_mixed_precision_roundtrip(self):
        from pysrc.tensor_format import DTYPE_INT8, DTYPE_BF16_BITS, read_tensor_file, write_tensor_file
        from pysrc.weights_compress import write_tensor_file_v2, read_tensor_file_v2, _pick_encoding, ENC_RAW, ENC_INT4
        q4 = np.array([[-7, 0, 7]], dtype=np.int8)
        q7 = np.array([[-63, -8, -7, 0, 7, 8, 63]], dtype=np.int8)
        scale = np.array([15586], dtype=np.uint16)
        entries = [('backbone.weight.q', DTYPE_INT8, q4),
                   ('unembedding.weight.q', DTYPE_INT8, q7),
                   ('unembedding.weight.scale', DTYPE_BF16_BITS, scale)]
        self.assertEqual(_pick_encoding('head', DTYPE_INT8, q7, {}), ENC_RAW)
        self.assertEqual(_pick_encoding('body', DTYPE_INT8, q4, {}), ENC_INT4)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / 'raw'; coded = Path(tmp) / 'coded'
            write_tensor_file(str(raw), entries)
            write_tensor_file_v2(str(coded), entries)
            for decoded in [read_tensor_file(str(raw)), read_tensor_file_v2(str(coded))]:
                self.assertEqual(list(decoded), [x[0] for x in entries])
                for name, code, value in entries:
                    self.assertEqual(decoded[name][0], code)
                    self.assertEqual(decoded[name][1].tobytes(), value.tobytes())


if __name__ == '__main__': unittest.main()
