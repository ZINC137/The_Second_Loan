"""Fixed explanation templates; keep claims consistent with actual policy inputs."""


def explain(reason_code):
    messages = {
        "repaid_step_up": (
            "Your previous loan was repaid, so we can consider a higher limit. Paying this loan on time may support a review next time.",
            "आपने पिछला ऋण चुका दिया है, इसलिए हम अधिक सीमा पर विचार कर सकते हैं। इस ऋण का समय पर भुगतान अगली बार समीक्षा में मदद कर सकता है।",
        ),
        "cautious_offer": (
            "We are offering a smaller amount to keep repayments manageable. Repaying on time may support a review next time.",
            "किस्तों को संभालने योग्य रखने के लिए हम कम राशि का प्रस्ताव दे रहे हैं। समय पर भुगतान अगली बार समीक्षा में मदद कर सकता है।",
        ),
    }
    en, hi = messages.get(reason_code, messages["cautious_offer"])
    return {"reason_en": en, "reason_hi": hi}
