# # from ..plugins import register_all_plugins
# from .sarvam.tts import SarvamTTSService
# from .ultravox.stt import UltravoxSTTService
# # register_all_plugins([SarvamTTSService, UltravoxSTTService])

# SarvamTTSService = SarvamTTSService(api_key='sk_rfvmrgwi_Tb83aJlmvX4u0E8rCQVeJOBc',voice_id='anushka')
# # SarvamTTSService = SarvamTTSService()
# UltravoxSTTService = UltravoxSTTService()


from .sarvam.tts import SarvamTTSService
from .ultravox.stt import UltravoxSTTService

__all__ = ["SarvamTTSService", "UltravoxSTTService"]
