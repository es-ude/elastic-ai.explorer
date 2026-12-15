from pathlib import Path

from iesude.data.archives import PlainFile, Zip

from elasticai.explorer.training.download import get_file_from_sciebo


class TestSciebo:
    def test_sciebo_download(self, tmp_path: Path):
        destination = tmp_path / "sciebo"
        get_file_from_sciebo(
            path_to_save=str(destination),
            file_path_in_sciebo="mnist.zip",
            file_type=Zip,
        )
        assert destination.is_dir()

    def test_sciebo_Plainfile(self, tmp_path: Path):
        # PlainFile stages the download one directory above the destination folder.
        destination = tmp_path / "data" / "test_data.csv"
        get_file_from_sciebo(
            path_to_save=str(destination),
            file_path_in_sciebo="test_dataset.csv",
            file_type=PlainFile,  # ty: ignore[invalid-argument-type]
        )
        assert destination.is_file()
