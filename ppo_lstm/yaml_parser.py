from ruamel.yaml import YAML


class YamlParser:
    """Simple YAML parser mirroring gtrxl/yaml_parser.py behavior.

    Loads a YAML file and exposes its contents via get_config().
    """

    def __init__(self, path: str):
        stream = open(path, "r", encoding="utf-8")
        yaml = YAML()
        yaml_args = yaml.load_all(stream)
        self._config = {}
        for data in yaml_args:
            self._config = dict(data)

    def get_config(self) -> dict:
        return self._config


