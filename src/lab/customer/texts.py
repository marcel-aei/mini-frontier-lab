"""The vocabulary of the synthetic customer: faults, policy facts, product attributes.

Every entry pairs the wording of the company's documents with the wording of its customers.
The two are deliberately different: a customer writes "the water pressure is low", the manual
says "the inlet pressure falls below 1.2 bar". That gap is what lexical search misses and what
an embedding model has to bridge. Numbers are drawn per company from the ``values`` of each
entry, so two companies share the language but not the facts.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fault:
    """One cause of an error code: how the manual states it and how a customer describes it."""

    key: str
    title: str
    doc: str  # manual sentence, {v} is the threshold
    fix: str
    symptoms: tuple[str, str]  # customer phrasings of "My <product> ..."; train, test
    values: tuple[str, ...]
    short: str  # what a support agent says in a chat


FAULTS: tuple[Fault, ...] = (
    Fault(
        "low_pressure",
        "Low inlet pressure",
        "The compressor stops when the inlet pressure falls below {v} bar.",
        "Refill the heating circuit to the nominal pressure and check the expansion vessel.",
        (
            "keeps switching off and the gauge on the water side shows almost nothing",
            "shuts down because there is not enough water pressure in the pipes",
        ),
        ("0.8", "1.0", "1.2", "1.4"),
        "the pressure in the heating circuit is too low",
    ),
    Fault(
        "overheat",
        "Discharge temperature too high",
        "Output is limited while the discharge line is hotter than {v} °C.",
        "Clean the evaporator fins and make sure the air path is free.",
        (
            "gets very hot and then runs at reduced power",
            "seems to overheat and throttles itself on warm afternoons",
        ),
        ("105", "110", "115", "120"),
        "the compressor runs too hot",
    ),
    Fault(
        "sensor_open",
        "Outdoor sensor open circuit",
        "The outdoor temperature sensor reads more than {v} kOhm, which indicates a broken wire.",
        "Check the sensor cable for damage and replace the sensor if the resistance stays high.",
        (
            "cannot tell how cold it is outside any more",
            "says the thermometer outside the house is missing",
        ),
        ("50", "80", "100", "150"),
        "the outdoor temperature sensor is disconnected",
    ),
    Fault(
        "fan_blocked",
        "Fan motor blocked",
        "The fan speed stays below {v} rpm although the motor is powered.",
        "Switch the unit off, remove leaves or ice from the fan and restart it.",
        (
            "has a propeller outside that no longer turns",
            "makes no air flow at the outdoor part, the blades stand still",
        ),
        ("100", "150", "200", "250"),
        "the fan cannot turn",
    ),
    Fault(
        "low_flow",
        "Insufficient flow in the heating circuit",
        "The flow rate in the heating circuit is below {v} litres per minute.",
        "Vent the radiators, open all valves and clean the dirt filter in the return line.",
        (
            "runs, but the radiators upstairs stay cold",
            "is on all day and still the rooms do not warm up",
        ),
        ("6", "8", "10", "12"),
        "too little water circulates through the system",
    ),
    Fault(
        "comms_lost",
        "Communication loss between indoor and outdoor unit",
        "No data has arrived over the bus for more than {v} seconds.",
        "Check the bus cable and its terminals, then power-cycle both units.",
        (
            "shows a blank control panel inside while the part outside keeps humming",
            "lost the connection between the display in the cellar and the box in the garden",
        ),
        ("30", "60", "90", "120"),
        "the indoor and outdoor units no longer talk to each other",
    ),
    Fault(
        "defrost",
        "Defrost cycle too long",
        "A defrost cycle took longer than {v} minutes.",
        "Make sure melt water can drain freely and that the unit is not standing in snow.",
        (
            "is covered in ice and takes ages to thaw",
            "freezes up in winter and stays white for a long time",
        ),
        ("12", "15", "20", "25"),
        "the defrosting takes too long",
    ),
    Fault(
        "undervoltage",
        "Supply voltage too low",
        "The supply voltage dropped below {v} V during operation.",
        "Have an electrician check the supply line and the fuse rating.",
        (
            "switches off whenever the lights in the house flicker",
            "turns itself off when the electricity in the building is weak",
        ),
        ("180", "190", "195", "200"),
        "the mains voltage is too low",
    ),
    Fault(
        "refrigerant_low",
        "Refrigerant charge low",
        "The suction pressure stayed below {v} bar for ten minutes, which indicates a leak.",
        "Call a certified technician to find the leak and recharge the refrigerant.",
        (
            "seems to be losing its coolant",
            "has an oily stain underneath and blows only lukewarm air",
        ),
        ("2.0", "2.5", "3.0", "3.5"),
        "refrigerant is leaking",
    ),
    Fault(
        "vibration",
        "Excessive vibration",
        "The vibration sensor measured more than {v} mm/s at the compressor mounts.",
        "Check the anti-vibration mounts and the base, and tighten loose panels.",
        (
            "rattles so loudly that the neighbours complain",
            "shakes and makes a clattering sound when it starts",
        ),
        ("4.5", "6.0", "7.1", "8.0"),
        "the compressor vibrates too strongly",
    ),
)


@dataclass(frozen=True)
class PolicyFact:
    """A company-wide fact: the document sentence and two questions that avoid its words."""

    key: str
    doc: str  # document key in POLICY_DOCS
    heading: str
    sentence: str  # {v} is the value
    questions: tuple[str, str, str]  # the first is for training, the others for testing
    values: tuple[str, ...]


POLICY_DOCS = {
    "service": "Service plans",
    "shipping": "Shipping and delivery",
    "returns": "Returns and refunds",
    "warranty": "Warranty terms",
    "data": "Remote monitoring and data protection",
    "installers": "Installer certification",
    "parts": "Spare parts",
    "hotline": "Support hotline",
    "payment": "Payment terms",
    "rma": "Workflow: return authorization",
    "visit": "Workflow: technician visit",
    "escalation": "Workflow: escalation",
    "firmware": "Workflow: firmware rollout",
}

POLICY_FACTS: tuple[PolicyFact, ...] = (
    PolicyFact(
        "basic_response",
        "service",
        "Service Basic",
        "With Service Basic, a technician is on site within {v} hours of the confirmed fault report.",
        (
            "How long do customers with the cheapest support contract wait for an engineer to arrive?",
            "If I only have the entry-level plan, how soon will someone come out to repair my system?",
            "For customers on the lowest service tier, what is the maximum wait for a repair visit?",
        ),
        ("72", "96", "120"),
    ),
    PolicyFact(
        "basic_price",
        "service",
        "Service Basic",
        "Service Basic costs {v} euros per year and includes the annual inspection.",
        (
            "What is the yearly fee of the entry-level maintenance contract?",
            "How much do I pay every twelve months for the simplest support package?",
            "What does the most basic service subscription cost per annum?",
        ),
        ("149", "169", "189"),
    ),
    PolicyFact(
        "plus_response",
        "service",
        "Service Plus",
        "With Service Plus, a technician is on site within {v} hours of the confirmed fault report.",
        (
            "With the mid-tier maintenance contract, how quickly does a repair person show up?",
            "How fast is an engineer at my house if I booked the middle package?",
            "What on-site arrival time is promised to holders of the second service tier?",
        ),
        ("24", "36", "48"),
    ),
    PolicyFact(
        "plus_price",
        "service",
        "Service Plus",
        "Service Plus costs {v} euros per year and includes spare parts up to 300 euros.",
        (
            "What does the mid-tier maintenance contract cost annually?",
            "How expensive is the middle support package per year?",
            "What is the annual charge for the second service tier?",
        ),
        ("279", "299", "329"),
    ),
    PolicyFact(
        "premium_response",
        "service",
        "Service Premium",
        "With Service Premium, a technician is on site within {v} hours, also on weekends.",
        (
            "What is the guaranteed arrival time of an engineer for top-tier contract holders?",
            "If I pay for the best package, how soon does a repair person come, even on a Sunday?",
            "How many hours may pass before help arrives for customers with the highest service tier?",
        ),
        ("4", "6", "8"),
    ),
    PolicyFact(
        "premium_price",
        "service",
        "Service Premium",
        "Service Premium costs {v} euros per year and includes all spare parts and labour.",
        (
            "How much is the top-tier maintenance contract per year?",
            "What is the annual fee for the most comprehensive support package?",
            "What do customers pay each year for the highest service tier?",
        ),
        ("549", "599", "649"),
    ),
    PolicyFact(
        "delivery_de",
        "shipping",
        "Delivery times",
        "Standard delivery within Germany takes {v} working days.",
        (
            "How many business days until an order reaches a customer in Hamburg?",
            "If I order today and live in Munich, when will the parcel arrive?",
            "How many working days does a standard parcel need inside the country?",
        ),
        ("2", "3", "4"),
    ),
    PolicyFact(
        "delivery_at",
        "shipping",
        "Delivery to Austria and Switzerland",
        "Orders to Austria arrive within {v} working days; Switzerland adds customs clearance.",
        (
            "How long does shipping take to Vienna?",
            "How many business days does a parcel need to get to Graz?",
            "How long does a parcel need to reach Salzburg?",
        ),
        ("4", "5", "6"),
    ),
    PolicyFact(
        "express_fee",
        "shipping",
        "Express delivery",
        "Express delivery on the next working day costs a surcharge of {v} euros.",
        (
            "What extra fee applies if I need the parcel faster?",
            "How much more do I pay to get my order tomorrow?",
            "What is the additional charge for next-day shipping?",
        ),
        ("29", "39", "49"),
    ),
    PolicyFact(
        "damage_report",
        "shipping",
        "Transport damage",
        "Transport damage must be reported within {v} days of delivery, with photos.",
        (
            "How long do I have to tell you that the box arrived broken?",
            "By when must I complain if the device was dented when the courier brought it?",
            "Within how many days must a courier-damaged unit be reported?",
        ),
        ("3", "5", "7"),
    ),
    PolicyFact(
        "restocking_fee",
        "returns",
        "Restocking fee",
        "Returned units that are not defective are charged a restocking fee of {v} percent.",
        (
            "What percentage is deducted when I send back a device I simply do not want?",
            "How much of the price do I lose if I return an unwanted heater that works fine?",
            "What deduction applies to an intact unit that a customer no longer wants?",
        ),
        ("10", "15", "20"),
    ),
    PolicyFact(
        "refund_days",
        "returns",
        "Refunds",
        "Refunds are paid within {v} days after the returned goods have been inspected.",
        (
            "How long until I get my money back after a return was accepted?",
            "When will the purchase price be transferred back to me after you checked the item?",
            "How quickly is a customer reimbursed once the returned item has been checked?",
        ),
        ("7", "10", "14"),
    ),
    PolicyFact(
        "registration_deadline",
        "warranty",
        "Registration bonus",
        "Customers who register their unit online within {v} days of installation receive a longer warranty.",
        (
            "By when must I sign up my unit on your website to get the longer cover?",
            "How many days after the fitter finished do I have to enrol the device online?",
            "What is the deadline for enrolling a newly fitted unit online?",
        ),
        ("30", "60", "90"),
    ),
    PolicyFact(
        "registration_bonus",
        "warranty",
        "Registration bonus extension",
        "Online registration extends the manufacturer's warranty by {v} additional years.",
        (
            "How much longer is the cover if I sign up my unit on the website?",
            "How many extra years of protection do I get for enrolling the device online?",
            "By how many years does enrolling online lengthen the guarantee?",
        ),
        ("2", "3"),
    ),
    PolicyFact(
        "wear_parts",
        "warranty",
        "Wear parts",
        "Wear parts such as filters and gaskets are covered for {v} months.",
        (
            "How long are consumables like filters protected against defects?",
            "For how many months will you replace a faulty seal for free?",
            "For how many months are filters and seals guaranteed?",
        ),
        ("6", "12", "24"),
    ),
    PolicyFact(
        "telemetry_retention",
        "data",
        "Data retention",
        "Operating data sent by connected units is stored for {v} months and then deleted.",
        (
            "How long do you keep the measurements my device sends to your servers?",
            "For how many months is the information my heater transmits kept?",
            "How many months do you hold on to sensor readings uploaded by installed units?",
        ),
        ("12", "18", "24"),
    ),
    PolicyFact(
        "deletion_days",
        "data",
        "Deletion requests",
        "Requests to delete personal data are completed within {v} days.",
        (
            "If I ask you to erase my information, how quickly is that done?",
            "How many days does it take until my account details are wiped after I ask?",
            "What is the turnaround for erasing a customer's personal records?",
        ),
        ("14", "21", "30"),
    ),
    PolicyFact(
        "certification_years",
        "installers",
        "Certification validity",
        "An installer certificate is valid for {v} years and must then be renewed.",
        (
            "For how long is a fitter's qualification from your training valid?",
            "How often does a plumber have to repeat your approval course?",
            "After how many years must a qualified fitter be re-approved?",
        ),
        ("2", "3", "5"),
    ),
    PolicyFact(
        "course_days",
        "installers",
        "Certification course",
        "The certification course takes {v} days and ends with a practical exam.",
        (
            "How long is the course to become an approved fitter?",
            "How many days of training does a plumber need before being allowed to install your systems?",
            "How many days does the approval training for fitters last?",
        ),
        ("2", "3", "4"),
    ),
    PolicyFact(
        "parts_years",
        "parts",
        "Availability",
        "Spare parts remain available for {v} years after the end of production of a model.",
        (
            "For how many years after a model is discontinued can I still buy components?",
            "How long will replacement pieces exist once a device is no longer made?",
            "How long after a product is discontinued are spares still sold?",
        ),
        ("10", "12", "15"),
    ),
    PolicyFact(
        "parts_delivery",
        "parts",
        "Spare part delivery",
        "Spare parts are delivered to certified installers within {v} working days.",
        (
            "How quickly do replacement components reach a repair shop?",
            "How many business days does a fitter wait for a new piece?",
            "How many working days does it take to ship a spare to a fitter?",
        ),
        ("1", "2", "3"),
    ),
    PolicyFact(
        "hotline_open",
        "hotline",
        "Opening hours",
        "The hotline is staffed Monday to Friday from {v}:00 to 18:00.",
        (
            "From what hour in the morning can I phone the help desk?",
            "When does your telephone support start answering calls on weekdays?",
            "At what time does the phone line open in the morning?",
        ),
        ("7", "8", "9"),
    ),
    PolicyFact(
        "callback_minutes",
        "hotline",
        "Callback",
        "Customers who leave a message receive a callback within {v} minutes during opening hours.",
        (
            "How fast does someone ring me back after I leave a voicemail with support?",
            "If nobody picks up, how many minutes until an agent returns my call?",
            "Within how many minutes is a missed caller phoned back?",
        ),
        ("30", "60", "90"),
    ),
    PolicyFact(
        "invoice_days",
        "payment",
        "Payment terms",
        "Invoices to business customers are due within {v} days.",
        (
            "How much time do companies have to settle a bill?",
            "By when must a trade customer have paid what they owe?",
            "What is the payment deadline for a trade customer's bill?",
        ),
        ("14", "30", "45"),
    ),
    PolicyFact(
        "early_discount",
        "payment",
        "Early payment discount",
        "A discount of {v} percent applies if an invoice is paid within ten days.",
        (
            "What reduction do I get for settling an invoice quickly?",
            "How much cheaper is it if I pay the bill right away?",
            "What percentage can be deducted for prompt payment of a bill?",
        ),
        ("2", "3"),
    ),
    PolicyFact(
        "rma_valid",
        "rma",
        "RMA number",
        "An RMA number is valid for {v} days; goods arriving later are refused.",
        (
            "How long can I wait before shipping a device after getting the return authorization?",
            "Until when must the package be with you once I have my return code?",
            "How many days is a return code usable before the parcel is refused?",
        ),
        ("14", "21", "30"),
    ),
    PolicyFact(
        "visit_cancel",
        "visit",
        "Cancellations",
        "Technician visits can be cancelled free of charge up to {v} hours before the appointment.",
        (
            "How late can I call off an engineer appointment without being charged?",
            "Until how many hours before the repair date can I postpone it for free?",
            "How many hours before a scheduled repair can it be cancelled at no cost?",
        ),
        ("12", "24", "48"),
    ),
    PolicyFact(
        "escalation_hours",
        "escalation",
        "Second level",
        "A ticket is escalated to second-level support after {v} hours without a solution.",
        (
            "After how long does an unresolved support case go to the specialists?",
            "When is my open complaint handed over to the experts if nobody fixed it?",
            "How many hours can a case stay unsolved before it moves to the next support level?",
        ),
        ("24", "48", "72"),
    ),
    PolicyFact(
        "rollout_share",
        "firmware",
        "Rollout waves",
        "New firmware is first installed on {v} percent of connected units, then on all.",
        (
            "What share of devices receives a new software version first?",
            "How many percent of the heaters get an update in the first round?",
            "What fraction of the fleet gets a new firmware in the first wave, in percent?",
        ),
        ("1", "5", "10"),
    ),
)

# Prose for the policy documents besides the facts, so the chunks are not one sentence long.
POLICY_FILLER = {
    "service": "All plans include remote diagnosis for connected units and access to the service app.",
    "shipping": "Large units are delivered on a pallet to the kerb; carrying them inside is not included.",
    "returns": "Returned goods must be sent in their original packaging with the RMA number visible.",
    "warranty": "The warranty does not cover damage caused by frost, flooding or installation errors.",
    "data": "Data is processed in data centres within the European Union.",
    "installers": "Certified installers are listed on the company website.",
    "parts": "Installers order spare parts through the partner portal.",
    "hotline": "Callers are asked for the serial number printed on the type plate.",
    "payment": "Private customers pay in advance or by direct debit.",
    "rma": "The RMA number is issued by the support team after the purchase date has been checked.",
    "visit": "The technician confirms the appointment by text message the day before.",
    "escalation": "Second-level support can order a replacement unit if a repair is not possible.",
    "firmware": "Units that report errors after an update are rolled back automatically.",
}


@dataclass(frozen=True)
class Attribute:
    """A product property that lives in a manual section without the product's name."""

    key: str
    section: str
    question: str  # {p} is the product name
    unit: str


ATTRIBUTES: tuple[Attribute, ...] = (
    Attribute("warranty_years", "Warranty and returns", "How many years of warranty come with the {p}?", "years"),
    Attribute("return_days", "Warranty and returns", "Within how many days can an unused {p} be sent back?", "days"),
    Attribute("service_months", "Maintenance", "How often does the {p} need a service, in months?", "months"),
    Attribute("noise_db", "Specifications", "How loud is the {p}, in dB(A)?", "dB(A)"),
    Attribute("weight_kg", "Specifications", "How much does the {p} weigh?", "kg"),
    Attribute("firmware", "Firmware", "What is the current firmware version of the {p}?", ""),
    Attribute("clearance_cm", "Installation", "How much free space does the {p} need on each side?", "cm"),
)  # fmt: skip

# Two-hop questions name an error code instead of the product. They ask for properties with many
# distinct values, so that reading another product's section rarely gives the right answer by luck.
HOP_QUESTIONS = {
    "weight_kg": "How much does the unit that reports error code {c} weigh, in kg?",
    "noise_db": "How loud, in dB(A), is the unit that reports error code {c}?",
    "firmware": "Which firmware version is current for the unit that reports error code {c}?",
}

FAMILIES = (
    "Aurel", "Brisa", "Calora", "Delma", "Eira", "Fjell", "Glimra", "Halvor", "Isola", "Juvik",
    "Kaldo", "Lumio",
)  # fmt: skip

KINDS = {
    "HP": ("air-to-water heat pump", "heating and hot water in family homes"),
    "HX": ("ground-source heat pump", "heating larger buildings from a borehole"),
    "WH": ("heat pump water heater", "hot water for households of up to six people"),
    "AC": ("split air conditioner", "cooling and heating single rooms"),
}

COMPANY_FIRST = ("Hollbrand", "Vossberg", "Kaltwerk", "Ostrava", "Brennfeld", "Talheim")
COMPANY_LAST = ("Heat Systems", "Thermal", "Climate Technology", "Heating")

FIRST_NAMES = (
    "Anna", "Ben", "Clara", "David", "Elif", "Felix", "Greta", "Hannes", "Ines", "Jonas",
    "Katrin", "Lukas", "Mara", "Nils", "Olga", "Paul", "Rosa", "Stefan", "Tara", "Uwe",
)  # fmt: skip

PLANS = ("Basic", "Plus", "Premium")

# Service bulletins name their product once, in the first section. The title does not.
BULLETIN_PROBLEMS = (
    ("A batch of expansion valves may stick in the closed position after a long standstill.", "expansion valve"),
    ("The condensate pump of early units may fail after about two years of operation.", "condensate pump"),
    ("A loose terminal in the power board may overheat under full load.", "power board terminal kit"),
    ("The display may freeze after a power cut and stop showing error messages.", "display module"),
    ("The pressure relief valve may open too early and drip continuously.", "pressure relief valve"),
    ("The fan bearing may wear early in coastal areas with salty air.", "fan bearing set"),
)  # fmt: skip

BULLETIN_QUESTIONS = (
    "Which part number has to be fitted to the {p} under its service bulletin?",
    "Within how many days must the service bulletin action on the {p} be carried out?",
)
