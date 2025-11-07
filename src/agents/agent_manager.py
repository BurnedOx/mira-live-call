import asyncio
from typing import Dict, List, Optional, Set
import uuid
from datetime import datetime, timedelta
import redis.asyncio as redis
from ..core.config import settings
from .profile import AgentProfile, AgentStatus, AgentCreationRequest, AgentUpdateRequest, AgentSearchCriteria
from ..utils.logger import get_logger


class AgentManager:
    """Manager for agent profiles and lifecycle"""
    
    def __init__(self, redis_url: Optional[str] = None):
        self.logger = get_logger(__name__)
        self.redis_url = redis_url or settings.redis_url
        self.redis_client = None
        self.agents: Dict[str, AgentProfile] = {}
        self.active_agents: Set[str] = set()
        self.agent_call_counts: Dict[str, int] = {}
        
        # Agent selection algorithms
        self.selection_algorithms = {
            "round_robin": self._round_robin_selection,
            "load_based": self._load_based_selection,
            "performance_based": self._performance_based_selection,
            "language_based": self._language_based_selection
        }
        
        self.logger.info("Initializing Agent Manager")
    
    async def initialize(self):
        """Initialize the agent manager and Redis connection"""
        try:
            self.redis_client = redis.from_url(self.redis_url, decode_responses=True)
            await self.redis_client.ping()
            self.logger.info("Redis connection established")
            
            # Load agents from Redis (if any)
            await self._load_agents_from_storage()
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Agent Manager: {e}")
            raise
    
    async def _load_agents_from_storage(self):
        """Load agents from Redis storage"""
        try:
            agent_keys = await self.redis_client.keys("agent:*")
            for key in agent_keys:
                agent_data = await self.redis_client.hgetall(key)
                if agent_data:
                    agent_profile = AgentProfile(**agent_data)
                    self.agents[agent_profile.agent_id] = agent_profile
                    
                    if agent_profile.status == AgentStatus.ACTIVE:
                        self.active_agents.add(agent_profile.agent_id)
            
            self.logger.info(f"Loaded {len(self.agents)} agents from storage")
            
        except Exception as e:
            self.logger.error(f"Error loading agents from storage: {e}")
    
    async def create_agent(self, creation_request: AgentCreationRequest) -> AgentProfile:
        """Create a new agent profile"""
        try:
            # Generate unique agent ID
            agent_id = f"agent-{uuid.uuid4().hex[:8]}"
            
            # Create agent profile
            agent_profile = AgentProfile(
                agent_id=agent_id,
                name=creation_request.name,
                description=creation_request.description,
                language=creation_request.language,
                supported_languages=creation_request.supported_languages or [creation_request.language],
                voice_id=creation_request.voice_id,
                voice_type=creation_request.voice_type,
                personality_traits=creation_request.personality_traits,
                domain_expertise=creation_request.domain_expertise,
                response_style=creation_request.response_style,
                audio_sample_path=creation_request.audio_sample_path,
                model_parameters=creation_request.model_parameters,
                max_concurrent_calls=creation_request.max_concurrent_calls,
                tags=creation_request.tags
            )
            
            # Store agent in memory and Redis
            self.agents[agent_id] = agent_profile
            await self._save_agent_to_storage(agent_profile)
            
            self.logger.info(f"Created new agent: {agent_id} - {creation_request.name}")
            return agent_profile
            
        except Exception as e:
            self.logger.error(f"Error creating agent: {e}")
            raise
    
    async def _save_agent_to_storage(self, agent_profile: AgentProfile):
        """Save agent profile to Redis"""
        if self.redis_client:
            agent_key = f"agent:{agent_profile.agent_id}"
            await self.redis_client.hset(agent_key, mapping=agent_profile.dict())
    
    async def get_agent(self, agent_id: str) -> Optional[AgentProfile]:
        """Get agent profile by ID"""
        return self.agents.get(agent_id)
    
    async def update_agent(self, agent_id: str, update_request: AgentUpdateRequest) -> Optional[AgentProfile]:
        """Update an existing agent profile"""
        if agent_id not in self.agents:
            self.logger.warning(f"Agent {agent_id} not found for update")
            return None
        
        agent_profile = self.agents[agent_id]
        
        # Update fields if provided
        if update_request.name is not None:
            agent_profile.name = update_request.name
        if update_request.description is not None:
            agent_profile.description = update_request.description
        if update_request.status is not None:
            agent_profile.status = update_request.status
            if update_request.status == AgentStatus.ACTIVE:
                self.active_agents.add(agent_id)
            else:
                self.active_agents.discard(agent_id)
        if update_request.voice_id is not None:
            agent_profile.voice_id = update_request.voice_id
        if update_request.voice_settings is not None:
            agent_profile.voice_settings.update(update_request.voice_settings)
        if update_request.personality_traits is not None:
            agent_profile.personality_traits = update_request.personality_traits
        if update_request.domain_expertise is not None:
            agent_profile.domain_expertise = update_request.domain_expertise
        if update_request.response_style is not None:
            agent_profile.response_style = update_request.response_style
        if update_request.max_concurrent_calls is not None:
            agent_profile.max_concurrent_calls = update_request.max_concurrent_calls
        if update_request.tags is not None:
            agent_profile.tags = update_request.tags
        
        agent_profile.update_timestamp()
        await self._save_agent_to_storage(agent_profile)
        
        self.logger.info(f"Updated agent: {agent_id}")
        return agent_profile
    
    async def delete_agent(self, agent_id: str) -> bool:
        """Delete an agent profile"""
        if agent_id not in self.agents:
            self.logger.warning(f"Agent {agent_id} not found for deletion")
            return False
        
        # Remove from memory and storage
        del self.agents[agent_id]
        self.active_agents.discard(agent_id)
        self.agent_call_counts.pop(agent_id, None)
        
        if self.redis_client:
            agent_key = f"agent:{agent_id}"
            await self.redis_client.delete(agent_key)
        
        self.logger.info(f"Deleted agent: {agent_id}")
        return True
    
    async def activate_agent(self, agent_id: str) -> bool:
        """Activate an agent for handling calls"""
        if agent_id not in self.agents:
            return False
        
        agent_profile = self.agents[agent_id]
        agent_profile.status = AgentStatus.ACTIVE
        self.active_agents.add(agent_id)
        
        agent_profile.update_timestamp()
        await self._save_agent_to_storage(agent_profile)
        
        self.logger.info(f"Activated agent: {agent_id}")
        return True
    
    async def deactivate_agent(self, agent_id: str) -> bool:
        """Deactivate an agent"""
        if agent_id not in self.agents:
            return False
        
        agent_profile = self.agents[agent_id]
        agent_profile.status = AgentStatus.INACTIVE
        self.active_agents.discard(agent_id)
        
        agent_profile.update_timestamp()
        await self._save_agent_to_storage(agent_profile)
        
        self.logger.info(f"Deactivated agent: {agent_id}")
        return True
    
    async def get_best_agent(self, language: str, domain: Optional[str] = None, 
                           algorithm: str = "load_based") -> Optional[AgentProfile]:
        """Select the best agent for a given language and domain"""
        if not self.active_agents:
            self.logger.warning("No active agents available")
            return None
        
        # Filter agents by language support
        language_agents = []
        for agent_id in self.active_agents:
            agent_profile = self.agents[agent_id]
            if agent_profile.validate_language_support(language):
                language_agents.append(agent_profile)
        
        if not language_agents:
            self.logger.warning(f"No agents found supporting language: {language}")
            return None
        
        # Apply selection algorithm
        selection_func = self.selection_algorithms.get(algorithm, self._load_based_selection)
        selected_agent = await selection_func(language_agents, domain)
        
        if selected_agent:
            self.logger.debug(f"Selected agent {selected_agent.agent_id} for language {language}")
        
        return selected_agent
    
    async def _round_robin_selection(self, agents: List[AgentProfile], domain: Optional[str] = None) -> AgentProfile:
        """Round-robin agent selection"""
        # Simple round-robin - get the next agent in sequence
        if not hasattr(self, '_round_robin_index'):
            self._round_robin_index = 0
        
        agent = agents[self._round_robin_index % len(agents)]
        self._round_robin_index += 1
        
        return agent
    
    async def _load_based_selection(self, agents: List[AgentProfile], domain: Optional[str] = None) -> AgentProfile:
        """Select agent based on current load"""
        best_agent = None
        lowest_load = float('inf')
        
        for agent in agents:
            current_load = self.agent_call_counts.get(agent.agent_id, 0)
            load_ratio = current_load / agent.max_concurrent_calls
            
            if load_ratio < lowest_load:
                lowest_load = load_ratio
                best_agent = agent
        
        return best_agent or agents[0]
    
    async def _performance_based_selection(self, agents: List[AgentProfile], domain: Optional[str] = None) -> AgentProfile:
        """Select agent based on performance metrics"""
        best_agent = None
        best_score = -1
        
        for agent in agents:
            # Calculate performance score (success rate weighted by response time)
            success_weight = agent.success_rate / 100
            response_weight = 1.0 / max(agent.average_response_time, 0.1)
            performance_score = success_weight * response_weight
            
            if performance_score > best_score:
                best_score = performance_score
                best_agent = agent
        
        return best_agent or agents[0]
    
    async def _language_based_selection(self, agents: List[AgentProfile], domain: Optional[str] = None) -> AgentProfile:
        """Select agent based on language proficiency"""
        best_agent = None
        best_proficiency = 0
        
        for agent in agents:
            # Prefer native speakers, then fluent, etc.
            proficiency_map = {
                "native": 4,
                "fluent": 3,
                "proficient": 2,
                "intermediate": 1,
                "basic": 0
            }
            
            proficiency = proficiency_map.get(agent.language_proficiency.value, 0)
            if proficiency > best_proficiency:
                best_proficiency = proficiency
                best_agent = agent
        
        return best_agent or agents[0]
    
    async def increment_agent_call_count(self, agent_id: str):
        """Increment call count for an agent"""
        self.agent_call_counts[agent_id] = self.agent_call_counts.get(agent_id, 0) + 1
    
    async def decrement_agent_call_count(self, agent_id: str):
        """Decrement call count for an agent"""
        if agent_id in self.agent_call_counts:
            self.agent_call_counts[agent_id] = max(0, self.agent_call_counts[agent_id] - 1)
    
    async def get_agent_load(self, agent_id: str) -> int:
        """Get current load for an agent"""
        return self.agent_call_counts.get(agent_id, 0)
    
    async def get_agent_utilization(self, agent_id: str) -> float:
        """Get utilization percentage for an agent"""
        if agent_id not in self.agents:
            return 0.0
        
        agent_profile = self.agents[agent_id]
        current_load = self.agent_call_counts.get(agent_id, 0)
        return (current_load / agent_profile.max_concurrent_calls) * 100
    
    async def search_agents(self, criteria: AgentSearchCriteria) -> List[AgentProfile]:
        """Search agents based on criteria"""
        matching_agents = []
        
        for agent in self.agents.values():
            if self._matches_criteria(agent, criteria):
                matching_agents.append(agent)
        
        # Sort by some criteria (e.g., success rate)
        matching_agents.sort(key=lambda a: a.success_rate, reverse=True)
        
        # Apply pagination
        start_idx = (criteria.page - 1) * criteria.page_size
        end_idx = start_idx + criteria.page_size
        
        return matching_agents[start_idx:end_idx]
    
    def _matches_criteria(self, agent: AgentProfile, criteria: AgentSearchCriteria) -> bool:
        """Check if agent matches search criteria"""
        # Language filter
        if criteria.languages and not any(
            lang in agent.supported_languages or lang == agent.language 
            for lang in criteria.languages
        ):
            return False
        
        # Status filter
        if criteria.status and agent.status != criteria.status:
            return False
        
        # Domain expertise filter
        if criteria.domain_expertise and not any(
            domain in agent.domain_expertise for domain in criteria.domain_expertise
        ):
            return False
        
        # Tags filter
        if criteria.tags and not any(tag in agent.tags for tag in criteria.tags):
            return False
        
        # Performance filters
        if criteria.min_success_rate and agent.success_rate < criteria.min_success_rate:
            return False
        
        if criteria.max_response_time and agent.average_response_time > criteria.max_response_time:
            return False
        
        return True
    
    async def get_agent_statistics(self) -> Dict:
        """Get overall agent statistics"""
        total_agents = len(self.agents)
        active_agents = len(self.active_agents)
        total_calls = sum(self.agent_call_counts.values())
        
        # Calculate average performance
        avg_success_rate = 0
        avg_response_time = 0
        
        if self.agents:
            avg_success_rate = sum(a.success_rate for a in self.agents.values()) / total_agents
            avg_response_time = sum(a.average_response_time for a in self.agents.values()) / total_agents
        
        return {
            "total_agents": total_agents,
            "active_agents": active_agents,
            "inactive_agents": total_agents - active_agents,
            "total_calls": total_calls,
            "average_success_rate": avg_success_rate,
            "average_response_time": avg_response_time,
            "total_utilization": sum(
                await self.get_agent_utilization(agent_id) 
                for agent_id in self.active_agents
            ) / max(active_agents, 1)
        }
    
    async def shutdown(self):
        """Clean shutdown of agent manager"""
        self.logger.info("Shutting down Agent Manager")
        
        if self.redis_client:
            await self.redis_client.close()
        
        self.agents.clear()
        self.active_agents.clear()
        self.agent_call_counts.clear()


class AgentPool:
    """Pool for managing agent availability and load balancing"""
    
    def __init__(self, agent_manager: AgentManager):
        self.agent_manager = agent_manager
        self.available_agents: Set[str] = set()
        self.busy_agents: Set[str] = set()
        self.agent_timeouts: Dict[str, asyncio.Task] = {}
        
    async def acquire_agent(self, language: str, timeout: float = 30.0) -> Optional[AgentProfile]:
        """Acquire an agent for a call with timeout"""
        try:
            # Try to get the best available agent
            agent = await self.agent_manager.get_best_agent(language)
            if agent and agent.agent_id not in self.busy_agents:
                await self._mark_agent_busy(agent.agent_id)
                return agent
            
            # Wait for agent to become available
            wait_start = asyncio.get_event_loop().time()
            while asyncio.get_event_loop().time() - wait_start < timeout:
                await asyncio.sleep(0.1)
                agent = await self.agent_manager.get_best_agent(language)
                if agent and agent.agent_id not in self.busy_agents:
                    await self._mark_agent_busy(agent.agent_id)
                    return agent
            
            return None
            
        except Exception as e:
            self.agent_manager.logger.error(f"Error acquiring agent: {e}")
            return None
    
    async def release_agent(self, agent_id: str):
        """Release an agent back to the pool"""
        if agent_id in self.busy_agents:
            self.busy_agents.remove(agent_id)
            self.available_agents.add(agent_id)
            
            # Cancel any timeout task
            if agent_id in self.agent_timeouts:
                self.agent_timeouts[agent_id].cancel()
                del self.agent_timeouts[agent_id]
    
    async def _mark_agent_busy(self, agent_id: str):
        """Mark an agent as busy"""
        self.busy_agents.add(agent_id)
        self.available_agents.discard(agent_id)
        
        # Set up timeout to automatically release agent if call hangs
        timeout_task = asyncio.create_task(self._agent_timeout_handler(agent_id))
        self.agent_timeouts[agent_id] = timeout_task
    
    async def _agent_timeout_handler(self, agent_id: str):
        """Handle agent timeout (release if call takes too long)"""
        await asyncio.sleep(300)  # 5 minutes timeout
        if agent_id in self.busy_agents:
            self.agent_manager.logger.warning(f"Agent {agent_id} timeout - releasing")
            await self.release_agent(agent_id)