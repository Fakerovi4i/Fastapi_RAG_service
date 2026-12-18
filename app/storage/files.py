import asyncio
from pathlib import Path


class FileStorage:
    def __init__(self, base_dir: str) -> None:
        self._base_dir = Path(base_dir)

    async def save(self, data: bytes, name: str) -> str:
        path = self._base_dir / name
        await asyncio.to_thread(self._write, path, data)
        return str(path)

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
