"""Configuration loader for TestDriver MCP."""

import os
from typing import Dict, Any, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class OllamaSettings(BaseSettings):
    """Ollama specific settings."""
    mode: str = Field("local", description="Ollama mode: local or cloud")
    host: str = Field("http://localhost:11434", description="Ollama host URL")
    model: str = Field("llama3", description="Model name")
    vision_model: str = Field("llava", description="Vision model name")
    temperature: float = Field(0.2, description="Temperature")
    timeout: int = Field(60, description="Timeout in seconds")
    api_key: Optional[str] = Field(None, description="API Key for cloud mode")

class BrowserSettings(BaseSettings):
    """Browser specific settings."""
    headless: bool = Field(False, description="Run browser in headless mode")
    viewport_width: int = Field(1280, description="Viewport width")
    viewport_height: int = Field(720, description="Viewport height")

class Config(BaseSettings):
    """
    Configuration manager for TestDriver.
    Reads from environment variables and optional .env file.
    """
    model_config = SettingsConfigDict(
        env_prefix="TESTDRIVER_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore"
    )

    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    browser: BrowserSettings = Field(default_factory=BrowserSettings)
    prompts: Dict[str, str] = Field(default_factory=dict)

    @property
    def ollama_host(self) -> str:
        return self.ollama.host
    
    @property
    def ollama_model(self) -> str:
        return self.ollama.model
    
    @property
    def ollama_vision_model(self) -> str:
        return self.ollama.vision_model
    
    @property
    def ollama_headers(self) -> Dict[str, str]:
        if self.ollama.mode == 'cloud' and self.ollama.api_key:
            return {'Authorization': f'Bearer {self.ollama.api_key}'}
        return {}
    
    @property
    def ollama_temperature(self) -> float:
        return self.ollama.temperature
    
    @property
    def ollama_timeout(self) -> int:
        return self.ollama.timeout
    
    @property
    def browser_headless(self) -> bool:
        return self.browser.headless
    
    @property
    def browser_viewport(self) -> Dict[str, int]:
        return {'width': self.browser.viewport_width, 'height': self.browser.viewport_height}

    def get_prompt(self, prompt_name: str, **kwargs) -> str:
        template = self.prompts.get(prompt_name, '')
        return template.format(**kwargs) if kwargs else template

# Global config instance
config = Config()
