"""Lecture des notes, et dossiers de sortie sur le disque local ou sur HDFS
(`hdfs://serveur/chemin`).

HDFS demande `CLASSPATH=$(hadoop classpath --glob)` et l'adresse complète du
serveur : `hdfs:///chemin` ne suffit pas à pyarrow.
"""

import io
import os

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from pyarrow import fs


def is_remote(path) -> bool:
    return "://" in str(path)


def notes_dataset(path) -> ds.Dataset:
    """Les notes : un fichier ou un dossier parquet, ou un fichier csv.

    Le csv est séparé par des virgules, en UTF-8, avec une ligne d'en-tête ; un texte
    qui contient des retours à la ligne ou des virgules doit être entre guillemets.
    `note_id` y est toujours lu comme une chaîne.
    """
    if str(path).lower().endswith(".csv"):
        csv_format = ds.CsvFileFormat(
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(column_types={"note_id": pa.string()}),
        )
        return ds.dataset(str(path), format=csv_format)
    return ds.dataset(path)


class Folder:
    def __init__(self, path):
        self.name = str(path)
        if is_remote(path):
            self.fs, self.root = fs.FileSystem.from_uri(self.name)
        else:
            self.fs, self.root = fs.LocalFileSystem(), os.path.abspath(self.name)

    def path(self, name: str) -> str:
        return f"{self.root.rstrip('/')}/{name}"

    def mkdir(self):
        self.fs.create_dir(self.root, recursive=True)

    def names(self) -> list:
        """Les fichiers du dossier ; rien s'il n'existe pas."""
        selector = fs.FileSelector(self.root, allow_not_found=True)
        infos = self.fs.get_file_info(selector)
        return sorted(i.base_name for i in infos if i.type == fs.FileType.File)

    def read_table(self, name: str) -> pa.Table:
        return pq.read_table(self.path(name), filesystem=self.fs)

    def read_parquet(self, name: str) -> pd.DataFrame:
        return self.read_table(name).to_pandas()

    def write_parquet(self, data, name: str):
        """Écrit sous un nom provisoire puis renomme : jamais de fichier à moitié
        écrit sous son nom définitif."""
        if isinstance(data, pd.DataFrame):
            data = pa.Table.from_pandas(data, preserve_index=False)
        tmp = self.path(f".{name}.tmp")
        pq.write_table(data, tmp, filesystem=self.fs)
        self.fs.move(tmp, self.path(name))

    def read_text(self, name: str):
        """Le contenu d'un petit fichier texte, ou None s'il n'existe pas."""
        info = self.fs.get_file_info(self.path(name))
        if info.type != fs.FileType.File:
            return None
        with self.fs.open_input_stream(self.path(name)) as stream:
            return stream.read().decode("utf-8")

    def write_text(self, text: str, name: str):
        with self.fs.open_output_stream(self.path(name)) as stream:
            stream.write(text.encode("utf-8"))

    def read_csv(self, name: str) -> pd.DataFrame:
        with self.fs.open_input_stream(self.path(name)) as stream:
            return pd.read_csv(io.BytesIO(stream.read()))

    def write_csv(self, df: pd.DataFrame, name: str):
        with self.fs.open_output_stream(self.path(name)) as stream:
            stream.write(df.to_csv(index=False).encode("utf-8"))
