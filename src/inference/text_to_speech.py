"""
Text-to-Speech Module

Converts recognized sign language gestures to spoken audio output.
"""

import pyttsx3
from typing import Optional


class TextToSpeech:
    """
    Text-to-Speech output for recognized signs
    
    Args:
        rate (int): Speech rate (words per minute, default: 150)
        volume (float): Volume level (0.0 to 1.0, default: 0.9)
        voice_index (int): Voice selection index (default: 0)
    """
    
    def __init__(self, rate: int = 150, volume: float = 0.9, voice_index: int = 0):
        self.engine = pyttsx3.init()
        
        # Set properties
        self.engine.setProperty('rate', rate)
        self.engine.setProperty('volume', volume)
        
        # Set voice
        voices = self.engine.getProperty('voices')
        if voice_index < len(voices):
            self.engine.setProperty('voice', voices[voice_index].id)
        
        self.enabled = True
    
    def speak(self, text: str):
        """
        Speak the given text
        
        Args:
            text (str): Text to speak
        """
        if self.enabled and text:
            self.engine.say(text)
            self.engine.runAndWait()
    
    def set_enabled(self, enabled: bool):
        """Enable or disable TTS"""
        self.enabled = enabled
    
    def set_rate(self, rate: int):
        """Set speech rate"""
        self.engine.setProperty('rate', rate)
    
    def set_volume(self, volume: float):
        """Set volume (0.0 to 1.0)"""
        self.engine.setProperty('volume', volume)
    
    def stop(self):
        """Stop current speech"""
        self.engine.stop()


if __name__ == "__main__":
    # Test TTS
    tts = TextToSpeech()
    print("Testing Text-to-Speech...")
    tts.speak("Hello! I am the sign language recognition system.")
    tts.speak("I can recognize ASL alphabet from A to Z.")
    print("Test complete!")
