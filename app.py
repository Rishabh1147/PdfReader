import streamlit as st


def main():
    st.set_page_config(page_title="PDF Reader", page_icon=":book:")

    st.header("Chat with multiple PDFs :books:")
    st.text_input("Ask me anything about the PDFs")

    with st.sidebar:
        st.subheader("Your documents")
        st.file_uploader("Upload your PDFs here and click on Process")
        st.button("Process")



if __name__ == '__main__':
    main()