
from abc import ABC, abstractmethod
from faster_whisper import WhisperModel

class Transcriber(ABC):
    @abstractmethod
    def transcribe(self, audio_file: str) -> str:
        """
        Transcribe audio file
        """
        pass


class LocalTranscriber(Transcriber):
    def __init__(self, model_size = "base"):
        self.model = WhisperModel(model_size)

    def transcribe(self, audio_file):
        segments, = self.model.transcribe(audio_file)
        return list(segments)