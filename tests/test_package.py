def test_package_exposes_version():
    import onus

    assert isinstance(onus.__version__, str)
    assert onus.__version__
