from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    company: str
    filename: str
    status: str
    error: str | None
    created_at: datetime
