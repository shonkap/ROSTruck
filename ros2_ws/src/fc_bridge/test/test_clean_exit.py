from fc_bridge.clean_exit import take_marker, write_marker


def test_marker_roundtrip(tmp_path):
    p = str(tmp_path / 'sub' / 'clean_exit')
    assert take_marker(p) is False          # first start / after a power cut
    write_marker(p)
    assert take_marker(p) is True           # after a clean stop
    assert take_marker(p) is False          # consumed: a later crash isn't "clean"
