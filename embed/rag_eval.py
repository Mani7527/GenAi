# from load import load_pdf
# from split import split_text
# from embed import build_vector_store
# from retrieve import retrieve
# from ask import ask
# import time

# pdf_path = "sample.pdf/digital.pdf"
# golden_set = [
#     (
#         "Who has primary responsibility for implementing and enforcing drinking water regulations under the SDWA?",

#         "Individual states have the primary responsibility for implementing and enforcing drinking water regulations, while the EPA oversees state efforts.",

#         "Under the Safe Drinking Water Act (SDWA), states have the primary responsibility for the implementation and enforcement of drinking water regulations, while the EPA is tasked with oversight of state efforts."
#     ),

#     (
#         "What is the EPA's Office of Water doing to identify deficiencies in LCR implementation?",

#         "The EPA's Office of Water is increasing oversight of state programs to identify and address deficiencies in the implementation of the Lead and Copper Rule.",

#         "To this end, the EPA's Office of Water is increasing oversight of state programs to identify and address any deficiencies in current implementation of the Lead and Copper Rule."
#     ),

#     (
#         "What information should states publish on their public websites regarding LCR sampling?",

#         "States should publish all LCR sampling protocols and guidance for identifying Tier 1 sites on their agency's public website.",

#         "Post on your agency's public website all state LCR sampling protocols and guidance for identification of Tier 1 sites (at which LCR sampling is required to be conducted)."
#     )
# ]

# store = build_vector_store(split_text(load_pdf(pdf_path)))

# hits, rrs, grounded, correctness, times = [],[],[],[],[]
# for question, ref_answer, ref_chunk in golden_set:
#     start = time.time()

#     chunks = retrieve(store, question)
#     context = "/n/n".join(c.page_content for c in chunks)
#     answer = ask(question, chunks)

#     times.append(time.time() - start)
#     rank = next((i for i, c in enumerate(chunks, 1) if ref_chunk.lower() in c.page_content.lower() ), None)

#     times.append(time.time() - start)

      
#     hits.append(1 if rank else 0)
#     rrs.append(1/rank if rank else 0)

#     grounded.append(1 if ref_chunk.lower() in context.lower() else 0)

#     correctness.append(1 if ref_answer.lower() in answer.lower() else 0)

#     print(f"Question: {question}")
#     print(f"Answer: {answer}")
#     print(f"Context: {context}")
#     print(f"Rank: {rank}")
#     print(f"Hits: {hits}")
#     print(f"RRs: {rrs}")
#     print(f"Grounded: {grounded}")
#     print(f"Correctness: {correctness}")
#     print(f"Times: {times}")




import time
from load import load_pdf
from split import split_text
from emeb import build_store
from ask import ask, llm

PDF_PATH = "sample.pdf/digital.pdf"

# question, reference answer, a short phrase expected in the right chunk
GOLDEN_SET = [
   (
           "Who has primary responsibility for implementing and enforcing drinking water regulations under the SDWA?",
   
           "Individual states have the primary responsibility for implementing and enforcing drinking water regulations, while the EPA oversees state efforts.",
   
           "Under the Safe Drinking Water Act (SDWA), states have the primary responsibility for the implementation and enforcement of drinking water regulations, while the EPA is tasked with oversight of state efforts."
       ),
   
       (
           "What is the EPA's Office of Water doing to identify deficiencies in LCR implementation?",
   
           "The EPA's Office of Water is increasing oversight of state programs to identify and address deficiencies in the implementation of the Lead and Copper Rule.",
   
           "To this end, the EPA's Office of Water is increasing oversight of state programs to identify and address any deficiencies in current implementation of the Lead and Copper Rule."
       ),
   
       (
           "What information should states publish on their public websites regarding LCR sampling?",
   
           "States should publish all LCR sampling protocols and guidance for identifying Tier 1 sites on their agency's public website.",
   
           "Post on your agency's public website all state LCR sampling protocols and guidance for identification of Tier 1 sites (at which LCR sampling is required to be conducted)."
       )
]

store = build_store(split_text(load_pdf(PDF_PATH)))

hits, rrs, grounded_list, correct_list, times = [], [], [], [], []

for question, reference, keyword in GOLDEN_SET:
    start = time.time()
    chunks = store.similarity_search(question, k=4)
    context = "\n\n".join(c.page_content for c in chunks)
    answer = ask(question, context)
    times.append(time.time() - start)

    rank = next((i for i, c in enumerate(chunks, 1) if keyword.lower() in c.page_content.lower()), None)
    hits.append(1 if rank else 0)
    rrs.append(1 / rank if rank else 0)

    grounded_list.append(llm.invoke(f"Context:\n{context}\nAnswer:\n{answer}\nIs the answer backed by the context? YES or NO.").content.strip().lower().startswith("yes"))
    correct_list.append(llm.invoke(f"Reference:\n{reference}\nAnswer:\n{answer}\nDo they match? YES or NO.").content.strip().lower().startswith("yes"))

n = len(GOLDEN_SET)
print("Hit@4:  ", sum(hits) / n)
print("MRR:    ", sum(rrs) / n)
print("Grounded:", sum(grounded_list) / n)
print("Correct: ", sum(correct_list) / n)
print("Avg cost/question (sec):", sum(times) / n)