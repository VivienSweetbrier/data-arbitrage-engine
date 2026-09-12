import json
import logging
from typing import List
from pydantic import BaseModel, Field
from openai import OpenAI
import instructor

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

# ==========================================
# 1. The Entity Extraction Ontology
# ==========================================
class BioEntities(BaseModel):
    bio_hash: str = Field(description="The exact hash provided in the prompt for this bio.")
    locations: List[str] = Field(description="Cities, states, or countries where the author lives or lived. Empty list if none.")
    institutions: List[str] = Field(description="Universities, MFA programs, or organizations the author is affiliated with. Empty list if none.")
    awards: List[str] = Field(description="Literary prizes, fellowships, or awards won. Empty list if none.")
    publications: List[str] = Field(description="Names of magazines, journals, or book titles the author has published. Empty list if none.")

class BioBatchExtraction(BaseModel):
    results: List[BioEntities] = Field(description="A list of extracted entities matching the exact order of the provided bios.")

# ==========================================
# 2. The Ollama (Llama 3) Integration
# ==========================================
class LocalEntityExtractor:
    def __init__(self, model_name: str = "llama3"):
        self.model_name = model_name
        # We wrap the standard OpenAI client with Instructor, pointing it at local Ollama
        self.client = instructor.from_openai(
            OpenAI(
                base_url="http://localhost:11434/v1",
                api_key="ollama-local", # Required by the SDK, but ignored by Ollama
            ),
            mode=instructor.Mode.JSON, # Forces Llama 3 to output raw JSON
        )

    def process_batch(self, batch: List[dict]) -> BioBatchExtraction:
        """
        Takes a batch of bios and prompts Llama 3 to extract structured data.
        Instructor handles schema enforcement and automatic retries if Llama 3 hallucinates.
        """
        # Construct the prompt payload
        payload = ""
        for item in batch:
            payload += f"--- BIO_HASH: {item['bio_hash']} ---\n{item['bio_raw']}\n\n"
            
        system_prompt = (
            "You are a precise literary data extraction system. "
            "Read the provided author bios and extract the exact locations, institutions, "
            "awards, and publications mentioned. Output strict JSON matching the schema."
        )

        try:
            # Instructor intercepts the call and forces the Pydantic schema
            extracted_data = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Extract entities from these bios:\n{payload}"},
                ],
                response_model=BioBatchExtraction,
                max_retries=3 # If Llama 3 breaks the JSON format, Instructor automatically re-prompts it with the error message
            )
            return extracted_data
        except Exception as e:
            logging.error(f"[!] Llama 3 Extraction Failed: {e}")
            return None

# ==========================================
# 3. Execution Pipeline
# ==========================================
def main():
    print("=== PHASE 2: LOCAL ENTITY EXTRACTION (OLLAMA) ===\n")
    
    # Mock data representing unprocessed rows pulled from PostgreSQL
    unprocessed_bios = [
        {
            "bio_hash": "hash_001",
            "bio_raw": "Zadie Smith is a British novelist, essayist, and short-story writer. She was elected a fellow of the Royal Society of Literature in 2002. In 2016, she won the Welt-Literaturpreis. Smith is currently a tenured professor in the Creative Writing faculty of New York University."
        },
        {
            "bio_hash": "hash_002",
            "bio_raw": "Carmen Maria Machado is the author of the memoir In the Dream House and the short story collection Her Body and Other Parties. She holds an MFA from the Iowa Writers' Workshop and has been awarded fellowships from the Guggenheim Foundation. She lives in Philadelphia."
        }
    ]
    
    print(f"[*] Sending batch of {len(unprocessed_bios)} bios to local Llama 3...")
    
    extractor = LocalEntityExtractor(model_name="llama3")
    
    # In production, we would loop over the DB in batches of 5
    result = extractor.process_batch(unprocessed_bios)
    
    if result:
        print("\n[+] Extraction Successful. Structured Output:")
        print(result.model_dump_json(indent=4))
        
        # Next step: UPDATE authors SET locations = ..., institutions = ... WHERE bio_hash = ...

if __name__ == "__main__":
    main()
