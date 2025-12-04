import pytest

from nemo.utils.callbacks.s3_checkpoint_io import S3CheckpointIO, TRUSTED_PREFIX_ENV


@pytest.fixture(autouse=True)
def clear_env(monkeypatch):
    monkeypatch.delenv(TRUSTED_PREFIX_ENV, raising=False)


def test_default_trusts_dirpath_prefix():
    io = S3CheckpointIO(dirpath='s3://trusted-bucket/base/prefix')
    # Should not raise for paths under the configured dirpath.
    io._ensure_trusted_path('s3://trusted-bucket/base/prefix/epoch=1.ckpt')


def test_untrusted_bucket_rejected():
    io = S3CheckpointIO(dirpath='s3://trusted-bucket/base/prefix')
    with pytest.raises(PermissionError):
        io._ensure_trusted_path('s3://evil-bucket/base/prefix/epoch=1.ckpt')


def test_env_var_extends_trust(monkeypatch):
    monkeypatch.setenv(
        TRUSTED_PREFIX_ENV, 's3://trusted-bucket/base/prefix,s3://shared-bucket'
    )
    io = S3CheckpointIO(dirpath='s3://trusted-bucket/base/prefix')

    # Allowed because env var added the shared bucket without requiring a prefix.
    io._ensure_trusted_path('s3://shared-bucket/any/path/epoch=2.ckpt')
