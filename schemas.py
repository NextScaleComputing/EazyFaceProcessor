from __future__ import annotations

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x: int = Field(ge=0, description="Left coordinate in pixels.")
    y: int = Field(ge=0, description="Top coordinate in pixels.")
    width: int = Field(gt=0, description="Box width in pixels.")
    height: int = Field(gt=0, description="Box height in pixels.")


class Photo(BaseModel):
    mediaType: str = Field(description="MIME type of the encoded image, e.g. image/jpeg.")
    base64: str = Field(description="Base64-encoded image bytes.")


class Encoding(BaseModel):
    type: str = Field(description="Embedding type identifier.")
    model: str = Field(description="Model used to generate the embedding.")
    dimensions: int = Field(description="Vector length (512 for ArcFace).")
    normalized: bool = Field(description="Whether the vector is L2-normalized.")
    values: list[float] = Field(min_length=512, max_length=512, description="512-dimensional face embedding.")


class Person(BaseModel):
    id: str = Field(description="Per-request face identifier (e.g. person-1).")
    confidence: float = Field(description="Detection confidence score.")
    boundingBox: BoundingBox
    photo: Photo = Field(description="Aligned 112x112 JPEG crop of the detected face.")
    encoding: Encoding | None = Field(default=None, description="Normalized 512-dim ArcFace embedding.")


class SourceImage(BaseModel):
    width: int = Field(gt=0, description="Source image width in pixels after EXIF orientation.")
    height: int = Field(gt=0, description="Source image height in pixels after EXIF orientation.")


class ProcessingResult(BaseModel):
    requestId: str = Field(description="Correlation ID supplied by caller or generated UUID.")
    status: str = Field(description="Processing status ('completed').")
    sourceImage: SourceImage
    coordinateSystem: str = Field(description="Coordinate origin system ('pixels-top-left').")
    detectionType: str = Field(description="Detection category ('face').")
    annotatedImage: Photo = Field(description="Source image annotated with face bounding boxes.")
    persons: list[Person] = Field(description="Detected faces with crops and embeddings.")


class HealthResult(BaseModel):
    status: str


class ReadinessResult(HealthResult):
    processor: str

