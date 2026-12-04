from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    pack: str = Field(description="InsightFace model pack name (e.g. buffalo_l, buffalo_s).")
    recognitionModel: str = Field(description="Full recognition model identifier.")
    embeddingDim: int = Field(description="Embedding vector dimensionality.")
    detSize: int = Field(description="Square detector input resolution in pixels.")
    enabledModules: list[str] = Field(description="Loaded InsightFace modules.")
    fingerprint: str = Field(description="Deterministic model version fingerprint for vector DB compatibility.")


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


class LandmarkPoint(BaseModel):
    name: str = Field(description="Landmark name (left_eye, right_eye, nose, left_mouth, right_mouth).")
    x: float = Field(description="X coordinate in source image pixels.")
    y: float = Field(description="Y coordinate in source image pixels.")


class FacePose(BaseModel):
    pitch: float = Field(description="Head pitch angle in degrees.")
    yaw: float = Field(description="Head yaw angle in degrees.")
    roll: float = Field(description="Head roll angle in degrees.")
    source: str = Field(description="Estimation source ('3d_landmarks' or '5pt_heuristic').")


class FaceSizeMetric(BaseModel):
    minSide: int = Field(ge=1, description="Minimum of face bounding box width and height in pixels.")
    areaRatio: float = Field(ge=0.0, le=1.0, description="Fraction of total image area covered by the face.")


class FaceQuality(BaseModel):
    overallScore: float = Field(ge=0.0, le=1.0, description="Composite face quality score (0..1).")
    blurScore: float = Field(ge=0.0, le=1.0, description="Normalized sharpness score (0..1, higher is sharper).")
    blurVariance: float = Field(ge=0.0, description="Raw Laplacian variance of the face crop.")
    brightness: float = Field(ge=0.0, le=255.0, description="Mean luminance of the face crop (0..255).")
    brightnessScore: float = Field(ge=0.0, le=1.0, description="Exposure quality score (0..1).")
    faceSize: FaceSizeMetric
    pose: FacePose | None = Field(default=None, description="Estimated head pose when landmarks are available.")
    isAcceptable: bool = Field(description="Whether the face meets baseline enrollment quality thresholds.")
    reasons: list[str] = Field(default_factory=list, description="Quality warning flags if any.")


class FaceAttributes(BaseModel):
    age: int | None = Field(default=None, description="Estimated age in years (requires genderage module).")
    gender: Literal["male", "female"] | None = Field(
        default=None, description="Estimated gender (requires genderage module)."
    )
    pose: FacePose | None = Field(default=None, description="Estimated head pose.")


class LivenessResult(BaseModel):
    isLive: bool = Field(description="True if liveness score meets or exceeds threshold.")
    score: float = Field(ge=0.0, le=1.0, description="Predicted live probability (0..1).")
    threshold: float = Field(ge=0.0, le=1.0, description="Decision threshold applied.")
    model: str = Field(description="Liveness ONNX model identifier.")


class Person(BaseModel):
    id: str = Field(description="Per-request face identifier (e.g. person-1).")
    confidence: float = Field(description="Detection confidence score.")
    boundingBox: BoundingBox
    photo: Photo | None = Field(default=None, description="Aligned 112x112 JPEG crop of the detected face.")
    encoding: Encoding | None = Field(default=None, description="Normalized 512-dim ArcFace embedding.")
    landmarks: list[LandmarkPoint] | None = Field(default=None, description="5-point facial landmarks.")
    quality: FaceQuality | None = Field(default=None, description="Face Quality Assessment metrics.")
    attributes: FaceAttributes | None = Field(default=None, description="Optional demographic & pose attributes.")
    liveness: LivenessResult | None = Field(default=None, description="Optional passive anti-spoofing result.")


class SourceImage(BaseModel):
    width: int = Field(gt=0, description="Source image width in pixels after EXIF orientation.")
    height: int = Field(gt=0, description="Source image height in pixels after EXIF orientation.")


class ProcessingResult(BaseModel):
    requestId: str = Field(description="Correlation ID supplied by caller or generated UUID.")
    status: str = Field(description="Processing status ('completed').")
    sourceImage: SourceImage
    coordinateSystem: str = Field(description="Coordinate origin system ('pixels-top-left').")
    detectionType: str = Field(description="Detection category ('face').")
    modelInfo: ModelInfo
    processingTimeMs: float = Field(ge=0.0, description="Server-side processing time in milliseconds.")
    annotatedImage: Photo | None = Field(
        default=None, description="Source image annotated with face bounding boxes."
    )
    persons: list[Person] = Field(description="Detected faces with crops, embeddings, and optional metadata.")


class CompareFaceMatch(BaseModel):
    sourceFaceId: str
    targetFaceId: str
    similarity: float = Field(ge=-1.0, le=1.0, description="Cosine similarity between L2-normalized embeddings.")
    matched: bool
    threshold: float


class CompareResult(BaseModel):
    requestId: str
    status: str
    threshold: float
    matched: bool
    similarity: float | None = Field(default=None, description="Highest pairwise cosine similarity.")
    sourceFaceCount: int = Field(ge=0)
    targetFaceCount: int = Field(ge=0)
    modelInfo: ModelInfo
    processingTimeMs: float = Field(ge=0.0)
    bestMatch: CompareFaceMatch | None = None
    matches: list[CompareFaceMatch] = Field(default_factory=list)


class EmbeddingCompareRequest(BaseModel):
    source: list[float] = Field(min_length=512, max_length=512, description="Source 512-dim face embedding.")
    targets: list[list[float]] = Field(
        min_length=1, max_length=1000, description="One or more target 512-dim face embeddings."
    )
    threshold: float = Field(default=0.4, ge=-1.0, le=1.0, description="Cosine similarity match threshold.")
    requestId: str = Field(default="", max_length=128, description="Optional correlation ID.")


class EmbeddingMatchItem(BaseModel):
    index: int = Field(ge=0)
    similarity: float = Field(ge=-1.0, le=1.0)
    matched: bool


class EmbeddingCompareResult(BaseModel):
    requestId: str
    status: str
    threshold: float
    bestMatchIndex: int | None = None
    bestSimilarity: float | None = None
    matched: bool
    results: list[EmbeddingMatchItem]
    processingTimeMs: float = Field(ge=0.0)


class BatchItemError(BaseModel):
    code: str
    message: str


class BatchItemResult(BaseModel):
    index: int = Field(ge=0)
    filename: str
    status: Literal["completed", "failed"]
    result: ProcessingResult | None = None
    error: BatchItemError | None = None


class BatchProcessingResult(BaseModel):
    requestId: str
    status: str
    total: int = Field(ge=0)
    succeeded: int = Field(ge=0)
    failed: int = Field(ge=0)
    processingTimeMs: float = Field(ge=0.0)
    items: list[BatchItemResult]


class RedactResult(BaseModel):
    requestId: str
    status: str
    method: Literal["blur", "pixelate", "solid"]
    sourceImage: SourceImage
    redactedFaceCount: int = Field(ge=0)
    boundingBoxes: list[BoundingBox]
    redactedImage: Photo
    processingTimeMs: float = Field(ge=0.0)


class LivenessFaceItem(BaseModel):
    id: str
    confidence: float
    boundingBox: BoundingBox
    liveness: LivenessResult


class LivenessCheckResult(BaseModel):
    requestId: str
    status: str
    sourceImage: SourceImage
    faces: list[LivenessFaceItem]
    processingTimeMs: float = Field(ge=0.0)


class HealthResult(BaseModel):
    status: str


class ReadinessResult(HealthResult):
    processor: str
    modelInfo: ModelInfo | None = None
    livenessEnabled: bool = False
