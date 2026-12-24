import asyncio
import hashlib
import hmac
import json
import os
import tempfile
import urllib.parse
import uuid
import time
from datetime import datetime, timedelta
from typing import List, Optional, Union
import logging
import httpx
import pytz
import requests
from bson import ObjectId
from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from google.cloud import storage
from openai import AsyncOpenAI
from pydantic import BaseModel
from pymongo import MongoClient
from pathlib import Path


# ============================================================================
# LLM GENERATION FUNCTIONS FOR CONTACT CENTER (Credit Cards & Loans)
# ============================================================================

async def generate_mom(transcript: str, title: str) -> str:
    """Generate Minutes of Meeting for contact center calls"""
    try:
        user_prompt = f"""
You are analyzing a contact center call recording between a bank representative and a customer regarding credit cards and/or loans.

CALL RECORDING TRANSCRIPT:
{transcript}

CALL TITLE: {title}

---

Create comprehensive Minutes of Meeting (MoM) with the following structure:

**Call Overview**
- Date/Time of call (if mentioned)
- Call duration
- Participants (Agent name/ID and Customer identifier if mentioned)
- Call type (Inbound/Outbound)
- Primary purpose (New application, Query resolution, Collection, Upsell, etc.)

**Customer Details**
- Customer name/ID (if mentioned)
- Existing relationship (existing customer, new prospect)
- Current products held (if discussed)
- Customer segment/profile (if identifiable)

**Discussion Points**
Organize by topic, include:
- Credit Card discussions (card type, features, limits, charges, benefits)
- Loan discussions (type, amount, tenure, interest rate, EMI, eligibility)
- Account queries or issues raised
- Fees and charges discussed
- Documentation requirements mentioned
- Eligibility criteria discussed
- Objections or concerns raised by customer

**Decisions Made**
- Application submitted/approved/rejected
- Credit limit sanctioned
- Loan amount approved
- Product selected
- Changes agreed upon

**Action Items**
Format: [Owner] - Action item - [Timeline/Deadline]
- Agent commitments
- Customer commitments
- Follow-up required
- Documents pending

**Next Steps**
- Immediate next actions
- Expected timeline
- Follow-up call scheduled (if any)

**Additional Notes**
- Special circumstances
- Escalations required
- Compliance notes

Guidelines:
- Keep total length 300-400 words
- Use bullet points for clarity
- Include specific numbers (amounts, percentages, dates)
- Capture customer sentiment when evident
- Note any compliance or regulatory mentions
- If information for a section is not available, skip that section
- Use clear, professional language
- Prioritize actionable information

Output ONLY the MoM with markdown formatting. No preamble or conclusion."""

        response = await openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2
        )
        
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error generating MoM: {str(e)}")
        return f"Error generating MoM: {str(e)}"


async def generate_summary(transcript: str) -> str:
    """Generate structured summary for contact center calls"""
    try:
        user_prompt = f"""
You are analyzing a contact center call recording between a bank representative and a customer regarding credit cards and/or loans.

CALL RECORDING TRANSCRIPT:
{transcript}

---

Create a structured summary by identifying and organizing content into relevant themes. Look for these 8 key themes when they appear:

**Priority Themes:**
1. **Customer Profile** - Customer background, existing relationships, current products, credit history mentions, employment/income details, segment classification
2. **Product Interest** - Credit cards or loans discussed, product features, benefits, eligibility criteria, specific requirements
3. **Pricing & Commercials** - Interest rates, processing fees, annual charges, EMI amounts, credit limits, promotional offers, waiver conditions
4. **Application Status** - New application, existing application tracking, approval status, sanction details, disbursement timeline
5. **Documentation & Compliance** - Documents required/submitted, KYC status, verification processes, regulatory mentions, consent obtained
6. **Customer Concerns** - Issues raised, complaints, objections, clarifications needed, competitor comparisons
7. **Resolution & Outcomes** - Solutions provided, approvals given, changes made, commitments from bank
8. **Action Items** - Follow-ups needed, pending actions, timelines, next steps, call-back scheduling

**Instructions:**
- ONLY include sections that have relevant content from the transcript
- If any theme is NOT discussed, skip it entirely - do not force empty sections
- DO NOT use numbering for sections
- Use section titles: **[Section Name]**
- Extract specific information - amounts, dates, product names, timelines
- Paraphrase naturally, don't copy transcript verbatim

**Guidelines:**
- Total length: 200-250 words across all sections
- Use bold markdown for section titles: **Section Name**
- 2-4 concise bullet points per section (8-20 words each)
- Include actual numbers, names, and specific details
- Use banking/financial terminology appropriately
- Focus on concrete information over generic statements
- If no content for a theme, skip that section completely
- Capture customer sentiment where evident (satisfied, frustrated, concerned)

**Critical:**
- Customer Profile should contain information about the customer that emerged in conversation
- Only include factual details mentioned in the call
- If customer background wasn't discussed, skip this section
- Keep each section focused and concise

Output ONLY the structured summary with markdown formatting. No introduction or conclusion."""

        response = await openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2
        )
        
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error generating summary: {str(e)}")
        return f"Error generating summary: {str(e)}"


async def generate_actions(transcript: str) -> str:
    """Generate actionable items from contact center calls"""
    try:
        user_prompt = f"""
You are analyzing a contact center call recording between a bank representative and a customer regarding credit cards and/or loans.

CALL RECORDING TRANSCRIPT:
{transcript}

---

Extract ALL actionable items from the call and organize them by owner. Create a structured action plan.

**Format Requirements:**

**Agent Actions**
For each action item:
- Clear description of what needs to be done
- Specific timeline or deadline (if mentioned)
- Priority level (Critical/High/Medium) if identifiable
- Dependencies (if any)

**Customer Actions**
For each action item:
- Clear description of what customer needs to do
- Documents or information required
- Deadline or timeline (if mentioned)
- Where to submit/what to do next

**Follow-up Required**
- Scheduled callbacks
- Application tracking
- Pending verifications
- Escalations needed

**Instructions:**
- Use this format: **[Owner]** - [Action] - [Timeline] - [Priority if applicable]
- Be specific and actionable
- Include all commitments made during the call
- Capture urgency/priority when mentioned
- Note any conditional actions ("if approved, then...")
- Include verification or confirmation actions
- List documentation actions separately
- Capture system/administrative actions (update CRM, send email, etc.)

**Guidelines:**
- Keep total output 150-200 words
- Use bullet points with clear action verbs
- Include deadlines/timelines when mentioned
- If no specific timeline mentioned, note as "ASAP" or "TBD"
- Separate immediate actions from pending/future actions
- If no actions in a category, skip that section
- Prioritize customer-impacting actions
- Include internal process actions (approvals, verifications)

**Example Format:**
**Agent Actions**
- Send application link to customer email - Within 2 hours - High
- Follow up on credit verification - 24 hours - Critical
- Update customer eligibility in system - Same day

**Customer Actions**
- Submit salary slips (last 3 months) - Within 48 hours
- Complete video KYC - By end of week
- Provide bank statements - 2 business days

**Follow-up Required**
- Callback scheduled for loan approval update - Jan 10, 2026
- Track application status - 3-5 business days

If NO action items are present in the call, output: "No specific action items identified in this call."

Output ONLY the action items with markdown formatting. No preamble or conclusion."""

        response = await openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2
        )
        
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error generating actions: {str(e)}")
        return f"Error generating actions: {str(e)}"


# ============================================================================
# LLM ANALYSIS FOR SIGNALS (NPS, SENTIMENT, TOPICS)
# ============================================================================

SIGNALS_TOPICS = [
    "Billing & Payments",
    "Technical Support",
    "Account Management",
    "Product Inquiries",
    "Returns & Refunds",
    "Shipping Status",
    "Complaints",
    "Other",
]

SIGNALS_EMOTIONS = [
    "Satisfied",
    "Neutral",
    "Frustrated",
    "Confused",
    "Angry",
    "Delighted",
]

SIGNALS_SENTIMENTS = ["positive", "neutral", "negative"]


def parse_llm_json(raw_text: str) -> dict:
    if not raw_text:
        return {}
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        lines = text.splitlines()
        if lines and lines[0].lower().startswith("json"):
            lines = lines[1:]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


def normalize_signals_result(data: dict) -> dict:
    sentiment = str(data.get("sentiment", "")).strip().lower()
    if sentiment not in SIGNALS_SENTIMENTS:
        sentiment = "neutral"

    emotion = str(data.get("emotion", "")).strip().title()
    if emotion not in SIGNALS_EMOTIONS:
        emotion = "Neutral"

    topic = str(data.get("topic_category", "")).strip()
    if topic not in SIGNALS_TOPICS:
        topic = "Other"

    nps_score = data.get("nps_score", 50)
    try:
        nps_score = int(round(float(nps_score)))
    except (TypeError, ValueError):
        nps_score = 50
    nps_score = max(0, min(100, nps_score))

    fcr = data.get("first_call_resolution", False)
    if isinstance(fcr, str):
        fcr = fcr.strip().lower() in {"true", "yes", "y", "1"}
    else:
        fcr = bool(fcr)

    return {
        "nps_score": nps_score,
        "topic_category": topic,
        "sentiment": sentiment,
        "emotion": emotion,
        "first_call_resolution": fcr,
    }


async def analyze_signals(transcript: str) -> dict:
    prompt = f"""
You are analyzing a customer support call transcript.

Return ONLY a JSON object with these fields:
- nps_score (integer 0-100)
- sentiment (one of: Positive, Neutral, Negative)
- emotion (one of: {", ".join(SIGNALS_EMOTIONS)})
- topic_category (one of: {", ".join(SIGNALS_TOPICS)})
- first_call_resolution (true/false)

If uncertain, use:
nps_score: 50
sentiment: Neutral
emotion: Neutral
topic_category: Other
first_call_resolution: false

Transcript:
{transcript}
    """

    response = await openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You return valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )

    raw = response.choices[0].message.content or ""
    try:
        parsed = parse_llm_json(raw)
    except (json.JSONDecodeError, TypeError):
        parsed = {}
    return normalize_signals_result(parsed)


# ============================================================================
# REST OF YOUR ORIGINAL CODE WITH FIXES
# ============================================================================

class AuthUser(BaseModel):
    email: str


async def verify_firebase_token(request: Request) -> Optional[AuthUser]:
    """
    Placeholder auth dependency. Replace with real Firebase token verification.
    """
    email = request.headers.get("x-user-email")
    return AuthUser(email=email.lower()) if email else None


load_dotenv()
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "accounts_key.json"

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("voice-analysis")

# Initialize FastAPI app
app = FastAPI(title="Fireflies Transcription API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MongoDB Setup
user = urllib.parse.quote_plus("admin")
pw = urllib.parse.quote_plus("AcmeaiPharma@123")
# mongo_uri = f"mongodb://{user}:{pw}@203.0.113.10:27017/?authSource=admin"
# mongo_client = MongoClient(mongo_uri)
# db = mongo_client["call_center_db"]
# collection = db["call_center_records"]
mongo_uri = "mongodb+srv://manansharma:user@example.com/?appName=pharma-acmeai-cluster"
mongo_client = MongoClient(mongo_uri)
db = mongo_client["contact-center"]
collection = db["contact-center-records"]
signals_collection = db["signals_records"]


def now_ist_str() -> str:
    """Return current time in IST formatted as YYYY-MM-DD HH:MM:SS"""
    ist_timezone = pytz.timezone("Asia/Kolkata")
    return datetime.now(ist_timezone).strftime("%Y-%m-%d %H:%M:%S")


def parse_ist_datetime(value: Optional[Union[str, datetime]]) -> Optional[datetime]:
    if not value:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return pytz.UTC.localize(value).astimezone(pytz.timezone("Asia/Kolkata"))
        return value.astimezone(pytz.timezone("Asia/Kolkata"))
    try:
        naive = datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
        return pytz.timezone("Asia/Kolkata").localize(naive)
    except (ValueError, TypeError):
        return None


def parse_ist_date(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        naive = datetime.strptime(value, "%Y-%m-%d")
        return pytz.timezone("Asia/Kolkata").localize(naive)
    except (ValueError, TypeError):
        return None


def get_record_datetime(record: dict) -> Optional[datetime]:
    value = record.get("created_at_dt") or record.get("created_at")
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return pytz.UTC.localize(value).astimezone(pytz.timezone("Asia/Kolkata"))
        return value.astimezone(pytz.timezone("Asia/Kolkata"))
    return parse_ist_datetime(value)


def compute_percent_change(current: float, previous: float) -> float:
    if previous == 0:
        return 0.0 if current == 0 else 100.0
    return round(((current - previous) / previous) * 100, 1)


def compute_average(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def build_mood_trends(records: List[dict], range_type: str) -> dict:
    if range_type == "today":
        hours = list(range(8, 21))
        labels = [f"{hour % 12 or 12}{'AM' if hour < 12 else 'PM'}" for hour in hours]
        buckets = {hour: {"positive": 0, "neutral": 0, "negative": 0} for hour in hours}
        for record in records:
            dt = get_record_datetime(record)
            if not dt:
                continue
            if dt.hour in buckets:
                sentiment = record.get("sentiment", "neutral")
                if sentiment in buckets[dt.hour]:
                    buckets[dt.hour][sentiment] += 1
        series = {"positive": [], "neutral": [], "negative": []}
        for hour in hours:
            total = sum(buckets[hour].values())
            for key in series:
                value = (buckets[hour][key] / total * 100) if total else 0
                series[key].append(round(value, 1))
        return {"labels": labels, **series}

    weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    buckets = {day: {"positive": 0, "neutral": 0, "negative": 0} for day in weekdays}
    for record in records:
        dt = get_record_datetime(record)
        if not dt:
            continue
        day_index = dt.weekday()
        if 0 <= day_index <= 5:
            day_label = weekdays[day_index]
            sentiment = record.get("sentiment", "neutral")
            if sentiment in buckets[day_label]:
                buckets[day_label][sentiment] += 1
    series = {"positive": [], "neutral": [], "negative": []}
    for day in weekdays:
        total = sum(buckets[day].values())
        for key in series:
            value = (buckets[day][key] / total * 100) if total else 0
            series[key].append(round(value, 1))
    return {"labels": weekdays, **series}


def build_hourly_volume(records: List[dict]) -> dict:
    hours = list(range(8, 21))
    labels = [f"{hour % 12 or 12}{'AM' if hour < 12 else 'PM'}" for hour in hours]
    counts = {hour: 0 for hour in hours}
    for record in records:
        dt = get_record_datetime(record)
        if not dt:
            continue
        if dt.hour in counts:
            counts[dt.hour] += 1
    values = [counts[hour] for hour in hours]
    return {"labels": labels, "values": values}
    if isinstance(value, datetime):
        return value
    try:
        naive = datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
        return pytz.timezone("Asia/Kolkata").localize(naive)
    except (ValueError, TypeError):
        return None


API_KEY = os.getenv("FIREFLIES_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DOMAIN_URL = os.getenv("DOMAIN_URL")
GCS_BUCKET_NAME = "acmeai_audios"
GRAPHQL_ENDPOINT = "https://api.example.com/graphql"
SIGNED_URL_EXPIRY = 3600
MIN_UPLOAD_SIZE_BYTES = 50 * 1024

# Initialize GCS client
storage_client = storage.Client()
bucket = storage_client.bucket(GCS_BUCKET_NAME)

openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

WEBHOOK_SECRET = os.getenv("FIREFLIES_WEBHOOK_SECRET")


@app.post("/webhook/fireflies")
async def fireflies_webhook(request: Request, x_hub_signature: str = Header(None)):
    """
    Webhook endpoint to receive notifications from Fireflies when transcription is complete
    """
    try:
        payload_bytes = await request.body()

        if x_hub_signature:
            computed_sig = hmac.new(
                WEBHOOK_SECRET.encode(),
                payload_bytes,
                hashlib.sha256,
            ).hexdigest()
            expected_signature = f"sha256={computed_sig}"
            if expected_signature != x_hub_signature:
                print("⚠️ Invalid webhook signature received")
                raise HTTPException(status_code=401, detail="Invalid webhook signature")
            print("✓ Webhook signature verified")
        else:
            print("⚠️ Warning: No signature provided in webhook request")

        payload = await request.json()
        print(f"📥 Received webhook from Fireflies: {payload}")

        meeting_id = payload.get("meetingId")
        event_type = payload.get("eventType")
        client_reference_id = payload.get("clientReferenceId")

        if not client_reference_id:
            print("⚠️ Webhook missing clientReferenceId")
            return {"status": "error", "message": "Missing clientReferenceId"}

        if not meeting_id:
            print("⚠️ Webhook missing meetingId")
            return {"status": "error", "message": "Missing meetingId"}

        if event_type != "Transcription completed":
            print(f"⚠️ Webhook received with event type: {event_type}")
            return {"status": "received", "message": f"Event type: {event_type}"}

        asyncio.create_task(process_completed_transcript(client_reference_id, meeting_id))

        return {
            "status": "success",
            "message": "Webhook received, processing started",
            "clientReferenceId": client_reference_id,
            "meetingId": meeting_id,
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error processing webhook: {str(e)}")
        return {"status": "error", "message": str(e)}


async def process_transcript_with_llm(detailed_text: str, title: str) -> dict:
    """Process transcript with all three LLM functions in parallel"""
    print("\n🤖 Starting parallel LLM processing...")
    start_time = time.time()
    
    # Run all three functions concurrently
    results = await asyncio.gather(
        generate_mom(detailed_text, title),
        generate_summary(detailed_text),
        generate_actions(detailed_text),
        return_exceptions=True
    )
    
    elapsed_time = time.time() - start_time
    print(f"✓ LLM processing completed in {elapsed_time:.2f} seconds")
    
    # Handle any exceptions
    mom = results[0] if not isinstance(results[0], Exception) else f"Error: {str(results[0])}"
    summary = results[1] if not isinstance(results[1], Exception) else f"Error: {str(results[1])}"
    actions = results[2] if not isinstance(results[2], Exception) else f"Error: {str(results[2])}"
    
    return {
        "mom": mom,
        "summary": summary,
        "actions": actions,
    }


async def process_completed_transcript(mongo_id: str, transcript_id: str):
    """
    Process the completed transcript after receiving webhook notification
    """
    try:
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        }

        query = """
        query Transcript($id: String!) {
          transcript(id: $id) {
            id
            title
            duration
            speakers {
              id
              name
            }
            analytics {
              speakers {
                speaker_id
                name
                duration
                word_count
                longest_monologue
                monologues_count
                duration_pct
                words_per_minute
              }
            }
            sentences {
              index
              text
              raw_text
              start_time
              end_time
              speaker_name
              speaker_id
            }
          }
        }
        """

        variables = {"id": transcript_id}
        payload = {"query": query, "variables": variables}

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(GRAPHQL_ENDPOINT, json=payload, headers=headers)

        if response.status_code != 200:
            raise Exception(f"Failed to fetch transcript: {response.text}")

        response_json = response.json()

        if "errors" in response_json:
            raise Exception(f"GraphQL errors: {response_json['errors']}")

        transcript_info = response_json["data"].get("transcript")

        formatted_time = now_ist_str()
        if not transcript_info or not transcript_info.get("sentences"):
            collection.update_one(
                {"_id": ObjectId(mongo_id)},
                {
                    "$set": {
                        "status": "Failed- Transcription Timeout",
                        "error": "Transcription taking longer than expected. Please check Fireflies dashboard.",
                        "updated_at": formatted_time,
                    }
                },
            )
            raise HTTPException(
                status_code=408,
                detail="Transcription taking longer than expected. Please check Fireflies dashboard.",
            )

        sentences = transcript_info["sentences"]
        duration = transcript_info.get("duration", 0)
        title = transcript_info.get("title", "Untitled Call")  # ADDED: Extract title

        speaker_id_to_name = {}
        unique_speaker_ids = set()

        for sentence in sentences:
            speaker_id = sentence.get("speaker_id")
            if speaker_id is not None:
                unique_speaker_ids.add(speaker_id)

        for speaker_num, speaker_id in enumerate(sorted(unique_speaker_ids), 1):
            speaker_id_to_name[speaker_id] = f"Speaker {speaker_num}"

        for sentence in sentences:
            speaker_id = sentence.get("speaker_id")
            if speaker_id is not None and speaker_id in speaker_id_to_name:
                sentence["speaker_name"] = speaker_id_to_name[speaker_id]
            else:
                sentence["speaker_name"] = "Unknown Speaker"

        detailed_transcript = []
        for s in sentences:
            speaker = s.get("speaker_name", "Unknown")
            start_time = s.get("start_time", 0)
            text = s.get("text", "")
            detailed_transcript.append(f"[{start_time:.2f}s] {speaker}: {text}")

        detailed_text = "\n".join(detailed_transcript)
        full_transcript = " ".join([s.get("text", "") for s in sentences])

        document = collection.find_one({"_id": ObjectId(mongo_id)})
        if not document:
            raise Exception(f"Document {mongo_id} not found in database")

        # FIXED: Pass title to process_transcript_with_llm
        llm_results = await process_transcript_with_llm(detailed_text, title)

        updated_fields = {
            "transcript_id": transcript_id,
            "duration_minutes": duration,
            "full_transcript": full_transcript,
            "detailed_transcript": detailed_transcript,
            "mom": llm_results["mom"],
            "summary": llm_results["summary"],
            "actions": llm_results["actions"],            
            "status": "Completed",
            "updated_at": formatted_time,
        }

        collection.update_one({"_id": ObjectId(mongo_id)}, {"$set": updated_fields})

        logger.info("[process_completed_transcript] Updated doc %s status Completed", mongo_id)

        try:
            signals_result = await analyze_signals(full_transcript or detailed_text)
            created_at = document.get("created_at")
            created_at_dt = parse_ist_datetime(created_at) or datetime.now(pytz.timezone("Asia/Kolkata"))
            signals_payload = {
                "call_id": mongo_id,
                "transcript_id": transcript_id,
                "created_at": created_at or formatted_time,
                "created_at_dt": created_at_dt,
                "duration_seconds": duration,
                "nps_score": signals_result["nps_score"],
                "topic_category": signals_result["topic_category"],
                "sentiment": signals_result["sentiment"],
                "emotion": signals_result["emotion"],
                "first_call_resolution": signals_result["first_call_resolution"],
                "updated_at": formatted_time,
            }
            signals_collection.update_one(
                {"call_id": mongo_id},
                {"$set": signals_payload},
                upsert=True,
            )
            logger.info("[process_completed_transcript] Updated signals record for %s", mongo_id)
        except Exception:
            logger.exception("Failed to generate/store signals analysis for %s", mongo_id)

    except Exception as e:
        logger.exception("Error processing completed transcript")
        formatted_time = now_ist_str()
        collection.update_one(
            {"_id": ObjectId(mongo_id)},
            {
                "$set": {
                    "status": "Failed",
                    "error": str(e),
                    "updated_at": formatted_time,
                }
            },
        )


def blocking_transcription_process(
    temp_file_path: str,
    original_filename: str,
    mongo_id: str,
):
    """
    This function contains all the blocking I/O and CPU-intensive work.
    It will be run in a separate thread.
    """
    try:
        file_extension = os.path.splitext(original_filename)[1] or ".mp3"
        gcs_object_name = f"uploads/{uuid.uuid4().hex}{file_extension}"
        blob = bucket.blob(gcs_object_name)

        blob.upload_from_filename(temp_file_path)
        print(f"✓ Uploaded to GCS: gs://{GCS_BUCKET_NAME}/{gcs_object_name}")

        os.unlink(temp_file_path)

        blob.make_public()
        public_url = blob.public_url
        print(f"✓ Blob is publicly accessible at: {public_url}")

        signed_url = blob.generate_signed_url(
            version="v4",
            expiration=SIGNED_URL_EXPIRY,
            method="GET",
        )
        print("✓ Generated signed URL")

        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        }

        upload_mutation = """
        mutation UploadAudio($input: AudioUploadInput!) {
          uploadAudio(input: $input) {
            success
            message
            title
          }
        }
        """

        unique_title = mongo_id

        variables = {
            "input": {
                "url": signed_url,
                "title": unique_title,
                "client_reference_id": mongo_id,
                "webhook": f"{DOMAIN_URL}/webhook/fireflies",
            }
        }

        payload = {"query": upload_mutation, "variables": variables}
        resp = requests.post(GRAPHQL_ENDPOINT, json=payload, headers=headers)

        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=f"Fireflies API error: {resp.text}")

        resp_json = resp.json()

        if "errors" in resp_json:
            raise HTTPException(status_code=400, detail=f"Fireflies upload error: {resp_json['errors']}")

        upload_result = resp_json["data"]["uploadAudio"]
        if not upload_result.get("success"):
            raise HTTPException(status_code=400, detail=f"Upload failed: {upload_result.get('message')}")

        print("✓ Audio uploaded to Fireflies successfully")
        print(f"✓ Webhook configured: {DOMAIN_URL}/webhook/fireflies")
        print(f"✓ Client Reference ID: {mongo_id}")

        formatted_time = now_ist_str()
        collection.update_one(
            {"_id": ObjectId(mongo_id)},
            {
                "$set": {
                    "gcs_uri": f"gs://{GCS_BUCKET_NAME}/{gcs_object_name}",
                    "public_url": public_url,
                    "signed_url": signed_url,
                    "status": "Transcribing",
                    "updated_at": formatted_time,
                    "uploaded_filename": original_filename,
                }
            },
        )

        print(f"✓ Updated MongoDB document {mongo_id} with GCS info and status: Transcribing")
        print("✓ Waiting for webhook callback from Fireflies...")

    except Exception as e:
        try:
            formatted_time = now_ist_str()
            collection.update_one(
                {"_id": ObjectId(mongo_id)},
                {
                    "$set": {
                        "status": "Failed - Upload Error",
                        "error": str(e),
                        "updated_at": formatted_time,
                    }
                },
            )
        except Exception as update_error:
            logger.warning("Failed to update error status in MongoDB: %s", update_error)

        logger.exception("Error in background transcription")


@app.post("/transcribe")
async def transcribe_audio(
    background_tasks: BackgroundTasks,
    audio_file: UploadFile = File(...),
    product_name: Optional[List[str]] = Form(None),
    customer: Optional[str] = Form(None),
    agent: Optional[str] = Form(None),
    current_user: Optional[AuthUser] = Depends(verify_firebase_token),
):
    try:
        hasher = hashlib.sha256()
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.filename)[1]) as temp_file:
            while content := await audio_file.read(1024 * 1024):
                temp_file.write(content)
                hasher.update(content)
            temp_file_path = temp_file.name
        logger.info("Saved upload to temp file %s", temp_file_path)
        file_hash = hasher.hexdigest()

        formatted_time = now_ist_str()
        created_by = current_user.email if current_user else None

        initial_document = {
            "product_name": product_name or [],
            "customer": customer,
            "agent": agent,
            "created_at": formatted_time,
            "original_filename": audio_file.filename,
            "file_hash": file_hash,
            "status": "Processing",
            "created_by": created_by,
        }

        insert_result = collection.insert_one(initial_document)
        mongo_id = str(insert_result.inserted_id)

        logger.info("Created MongoDB document %s status=Processing", mongo_id)

        # FIXED: Corrected function signature
        background_tasks.add_task(
            blocking_transcription_process,
            temp_file_path,
            audio_file.filename,  # FIXED: was product_name (wrong parameter)
            mongo_id,
        )

        return {
            "status": "success",
            "message": "Audio upload successful. Transcription is being processed in the background.",
            "document_id": mongo_id,
            "processing_status": "Processing",
        }

    except Exception as e:
        logger.exception("Error in /transcribe for file %s", getattr(audio_file, "filename", "unknown"))
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/transcript/{mongo_id}")
async def get_transcript(mongo_id: str, current_user: Optional[AuthUser] = Depends(verify_firebase_token)):
    """
    Retrieve a transcript from MongoDB by its ID
    """
    try:
        document = collection.find_one({"_id": ObjectId(mongo_id)})

        if not document:
            raise HTTPException(status_code=404, detail="Transcript not found")

        document["_id"] = str(document["_id"])
        return JSONResponse(content=document)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/transcripts/all")
async def get_all_transcripts(current_user: Optional[AuthUser] = Depends(verify_firebase_token)):
    """
    Retrieve all transcription records from MongoDB.
    """
    try:
        all_records = []
        cursor = collection.find({"isDeleted": {"$ne": True}})

        for document in cursor:
            document["_id"] = str(document["_id"])
            all_records.append(document)

        print(f"📊 Retrieved {len(all_records)} recordings")
        return JSONResponse(content=all_records)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")


@app.get("/signals/dashboard")
async def get_signals_dashboard(
    date: Optional[str] = None,
    mood_range: Optional[str] = None,
    range: str = "today",
    current_user: Optional[AuthUser] = Depends(verify_firebase_token),
):
    """
    Aggregate signals data for dashboard display.
    """
    mood_range_value = (mood_range or range or "today").lower().strip()
    if mood_range_value not in {"today", "week"}:
        mood_range_value = "today"

    ist_timezone = pytz.timezone("Asia/Kolkata")
    selected_date = parse_ist_date(date)
    if date and not selected_date:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD.")
    anchor_ist = selected_date or datetime.now(ist_timezone)

    day_start = anchor_ist.replace(hour=0, minute=0, second=0, microsecond=0)
    day_end = day_start + timedelta(days=1)
    prev_day_start = day_start - timedelta(days=1)
    prev_day_end = day_start
    comparison_label = "yesterday" if not selected_date or day_start.date() == datetime.now(ist_timezone).date() else "previous day"

    if mood_range_value == "today":
        mood_start = day_start
        mood_end = day_end
    else:
        mood_start = anchor_ist - timedelta(days=anchor_ist.weekday())
        mood_start = mood_start.replace(hour=0, minute=0, second=0, microsecond=0)
        mood_end = mood_start + timedelta(days=6)

    records = list(signals_collection.find({}))
    duration_map = {
        str(doc.get("_id")): doc.get("duration_minutes")
        for doc in collection.find({}, {"_id": 1, "duration_minutes": 1})
    }
    for record in records:
        record_dt = get_record_datetime(record)
        record["_dt"] = record_dt

    current_records = [r for r in records if r.get("_dt") and day_start <= r["_dt"] < day_end]
    previous_records = [r for r in records if r.get("_dt") and prev_day_start <= r["_dt"] < prev_day_end]
    mood_records = [r for r in records if r.get("_dt") and mood_start <= r["_dt"] < mood_end]

    def extract_duration(record: dict) -> float:
        value = record.get("duration_minutes")
        if value is None:
            value = duration_map.get(str(record.get("call_id")))
        if value is None:
            value = record.get("duration_seconds")
        try:
            minutes = float(value)
            return minutes * 60
        except (TypeError, ValueError):
            return 0.0

    current_durations = [extract_duration(r) for r in current_records]
    previous_durations = [extract_duration(r) for r in previous_records]

    total_calls = len(current_records)
    prev_calls = len(previous_records)

    avg_handle_time = compute_average(current_durations)
    prev_avg_handle_time = compute_average(previous_durations)

    current_fcr_rate = compute_average(
        [1.0 if r.get("first_call_resolution") else 0.0 for r in current_records]
    ) * 100
    prev_fcr_rate = compute_average(
        [1.0 if r.get("first_call_resolution") else 0.0 for r in previous_records]
    ) * 100

    current_nps = compute_average([r.get("nps_score", 0) for r in current_records])
    prev_nps = compute_average([r.get("nps_score", 0) for r in previous_records])

    kpis = {
        "total_calls": {
            "value": total_calls,
            "change_pct": compute_percent_change(total_calls, prev_calls),
        },
        "avg_handle_time_seconds": {
            "value": int(round(avg_handle_time)),
            "change_pct": compute_percent_change(avg_handle_time, prev_avg_handle_time),
        },
        "first_call_resolution": {
            "value": round(current_fcr_rate, 1),
            "change_pct": compute_percent_change(current_fcr_rate, prev_fcr_rate),
        },
        "nps_score": {
            "value": int(round(current_nps)),
            "change_pct": compute_percent_change(current_nps, prev_nps),
        },
        "comparison_label": comparison_label,
    }

    mood_trends = build_mood_trends(mood_records, mood_range_value)

    emotions_count = {emotion: 0 for emotion in SIGNALS_EMOTIONS}
    for record in current_records:
        emotion = record.get("emotion")
        if emotion in emotions_count:
            emotions_count[emotion] += 1
    emotion_breakdown = []
    for emotion, count in sorted(emotions_count.items(), key=lambda item: item[1], reverse=True):
        percent = (count / total_calls * 100) if total_calls else 0
        emotion_breakdown.append(
            {"label": emotion, "count": count, "percent": round(percent, 1)}
        )

    topic_counts = {topic: 0 for topic in SIGNALS_TOPICS}
    prev_topic_counts = {topic: 0 for topic in SIGNALS_TOPICS}
    for record in current_records:
        topic = record.get("topic_category")
        if topic in topic_counts:
            topic_counts[topic] += 1
    for record in previous_records:
        topic = record.get("topic_category")
        if topic in prev_topic_counts:
            prev_topic_counts[topic] += 1

    topics = []
    for topic, count in topic_counts.items():
        percent = (count / total_calls * 100) if total_calls else 0
        prev_count = prev_topic_counts.get(topic, 0)
        if count > prev_count:
            trend = "up"
        elif count < prev_count:
            trend = "down"
        else:
            trend = "flat"
        topics.append(
            {
                "label": topic,
                "count": count,
                "percent": round(percent, 1),
                "trend": trend,
            }
        )
    topics.sort(key=lambda item: item["count"], reverse=True)

    weekly_labels = []
    weekly_aht = []
    weekly_fcr = []
    weekly_nps = []
    current_week_start = anchor_ist - timedelta(days=anchor_ist.weekday())
    current_week_start = current_week_start.replace(hour=0, minute=0, second=0, microsecond=0)
    week_starts = [
        current_week_start - timedelta(weeks=3),
        current_week_start - timedelta(weeks=2),
        current_week_start - timedelta(weeks=1),
        current_week_start,
    ]
    for index, week_start in enumerate(week_starts, 1):
        week_end = week_start + timedelta(days=7)
        week_records = [r for r in records if r.get("_dt") and week_start <= r["_dt"] < week_end]
        week_durations = [extract_duration(r) for r in week_records]
        week_aht = compute_average(week_durations)
        week_fcr = compute_average(
            [1.0 if r.get("first_call_resolution") else 0.0 for r in week_records]
        ) * 100
        week_nps = compute_average([r.get("nps_score", 0) for r in week_records])
        weekly_labels.append(f"W{index}")
        weekly_aht.append(round(week_aht, 1))
        weekly_fcr.append(round(week_fcr, 1))
        weekly_nps.append(round(week_nps, 1))

    hourly_volume = build_hourly_volume(current_records)
    peak_hour = None
    peak_value = None
    if hourly_volume["values"]:
        peak_value = max(hourly_volume["values"])
        if peak_value > 0:
            peak_index = hourly_volume["values"].index(peak_value)
            peak_hour = hourly_volume["labels"][peak_index]

    peak_note = ""
    if peak_hour and peak_value is not None:
        peak_note = f"Peak hour: {peak_hour} ({peak_value} calls)"

    return {
        "range": mood_range_value,
        "kpis": kpis,
        "mood_trends": mood_trends,
        "emotion_breakdown": emotion_breakdown,
        "topics": topics,
        "weekly_trends": {
            "labels": weekly_labels,
            "aht": weekly_aht,
            "fcr": weekly_fcr,
            "nps": weekly_nps,
        },
        "hourly_volume": hourly_volume,
        "peak_note": peak_note,
    }


@app.post("/transcript/{mongo_id}/delete")
async def soft_delete_transcript(mongo_id: str, current_user: Optional[AuthUser] = Depends(verify_firebase_token)):
    """
    Soft delete a transcript by setting isDeleted to True.
    """
    try:
        result = collection.update_one(
            {"_id": ObjectId(mongo_id)},
            {"$set": {"isDeleted": True, "updated_at": now_ist_str()}},
        )

        if result.matched_count == 0:
            raise HTTPException(status_code=404, detail="Transcript not found")

        return {"status": "success", "message": "Transcript marked as deleted", "document_id": mongo_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
