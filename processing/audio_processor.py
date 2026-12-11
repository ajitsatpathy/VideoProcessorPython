import os
import shutil
from pathlib import Path
import ffmpeg

from utils.logger import logger
from utils.platform_utils import find_ffmpeg_executable

class AudioProcessor:
    @staticmethod
    def get_ffmpeg_path():
        return find_ffmpeg_executable()

    @staticmethod
    def add_background_music(video_path, music_path, output_path, volume=0.5):
        """
        Overlays background music onto the video using FFmpeg.
        Loops the audio if it's shorter than the video, and cuts it at the video's end.
        """
        # Resolve paths safely across platforms
        safe_video = Path(os.path.expanduser(str(video_path)))
        safe_music = Path(os.path.expanduser(str(music_path)))
        safe_output = Path(os.path.expanduser(str(output_path)))

        resolved_video = str(safe_video.resolve()) if safe_video.exists() else str(safe_video)
        resolved_music = str(safe_music.resolve()) if safe_music.exists() else str(safe_music)
        resolved_output = str(safe_output)

        logger.info(f"Adding background music: {resolved_music} to {resolved_video}")
        ffmpeg_cmd = AudioProcessor.get_ffmpeg_path()
        if not ffmpeg_cmd:
            logger.error("FFmpeg executable could not be found.")
            return False

        try:
            video = ffmpeg.input(resolved_video)
            
            # Select audio stream explicitly and loop indefinitely
            audio = ffmpeg.input(resolved_music, stream_loop=-1)['a'].filter('volume', volume)
            
            # shortest=None ensures the output stops when the shortest stream (the video) ends
            out = ffmpeg.output(
                video['v'], 
                audio, 
                resolved_output, 
                vcodec='copy', 
                acodec='aac', 
                shortest=None
            )
            
            ffmpeg.run(out, cmd=ffmpeg_cmd, overwrite_output=True, quiet=True)
            logger.info("Background music added successfully.")
            return True
        except ffmpeg.Error as e:
            err_msg = e.stderr.decode('utf-8', errors='ignore') if e.stderr else str(e)
            logger.error(f"FFmpeg error during audio processing: {err_msg}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error in audio processing: {e}")
            return False
