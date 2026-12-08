#!/usr/bin/env python3
"""
PDF text extraction utilities for the knowledge graph generator.
"""
import pdfplumber
import requests
import re
from bs4 import BeautifulSoup
from typing import Optional, List, Dict, Tuple
import logging
import time
from urllib.parse import urljoin, urlparse

logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text from a PDF file using pdfplumber.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        Extracted text as a string
        
    Raises:
        FileNotFoundError: If the PDF file doesn't exist
        Exception: If PDF extraction fails
    """
    print(f"📄 Starting PDF text extraction from: {pdf_path}")
    
    try:
        text_content = []
        
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            print(f"📖 PDF contains {total_pages} pages")
            logger.info(f"Processing PDF with {total_pages} pages")
            
            for page_num, page in enumerate(pdf.pages, 1):
                print(f"  📑 Processing page {page_num}/{total_pages}...", end=" ")
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text_content.append(page_text)
                        print(f"✅ ({len(page_text)} chars)")
                        logger.debug(f"Extracted {len(page_text)} characters from page {page_num}")
                    else:
                        print("⚠️  No text found")
                        logger.warning(f"No text found on page {page_num}")
                except Exception as e:
                    print(f"❌ Error: {e}")
                    logger.warning(f"Failed to extract text from page {page_num}: {e}")
                    continue
        
        full_text = "\n\n".join(text_content)
        
        if not full_text.strip():
            raise Exception("No text could be extracted from the PDF")
            
        print(f"✅ PDF extraction complete: {len(full_text):,} characters extracted")
        logger.info(f"Successfully extracted {len(full_text)} characters from PDF")
        return full_text
        
    except FileNotFoundError:
        print(f"❌ PDF file not found: {pdf_path}")
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    except Exception as e:
        print(f"❌ PDF extraction failed: {e}")
        raise Exception(f"Failed to extract text from PDF: {e}")


def save_extracted_text(text: str, output_path: str) -> None:
    """
    Save extracted text to a file.
    
    Args:
        text: The text content to save
        output_path: Path where to save the text file
    """
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(text)
        logger.info(f"Saved extracted text to {output_path}")
    except Exception as e:
        raise Exception(f"Failed to save text to {output_path}: {e}")


def pdf_to_text_file(pdf_path: str, output_path: Optional[str] = None) -> str:
    """
    Convert a PDF file to a text file.
    
    Args:
        pdf_path: Path to the input PDF file
        output_path: Path for the output text file. If None, uses PDF name with .txt extension
        
    Returns:
        Path to the created text file
    """
    if output_path is None:
        # Create output path by replacing .pdf with .txt
        if pdf_path.lower().endswith('.pdf'):
            output_path = pdf_path[:-4] + '.txt'
        else:
            output_path = pdf_path + '.txt'
    
    text = extract_text_from_pdf(pdf_path)
    save_extracted_text(text, output_path)
    
    return output_path


def extract_urls_from_text(text: str) -> List[str]:
    """
    Extract URLs from text using regex patterns.
    
    Args:
        text: Text content to search for URLs
        
    Returns:
        List of found URLs
    """
    print(f"🔍 Searching for URLs in text ({len(text):,} characters)...")
    
    # Pattern to match HTTP/HTTPS URLs
    url_pattern = r'https?://[^\s<>"\[\]{}|\\^`]+'
    urls = re.findall(url_pattern, text, re.IGNORECASE)
    print(f"  📋 Found {len(urls)} raw URL matches")
    
    # Clean up URLs (remove trailing punctuation)
    cleaned_urls = []
    for url in urls:
        # Remove trailing punctuation that's not part of the URL
        url = re.sub(r'[.,;:!?\)\]}>"\']$', '', url)
        if url and len(url) > 10:  # Basic validation
            cleaned_urls.append(url)
    
    unique_urls = list(set(cleaned_urls))  # Remove duplicates
    print(f"  ✅ Extracted {len(unique_urls)} unique valid URLs")
    
    if unique_urls:
        print("  📝 URLs found:")
        for i, url in enumerate(unique_urls[:5], 1):  # Show first 5
            print(f"    {i}. {url}")
        if len(unique_urls) > 5:
            print(f"    ... and {len(unique_urls) - 5} more")
    
    return unique_urls


def fetch_web_content(url: str, timeout: int = 30) -> Optional[str]:
    """
    Fetch and extract text content from a web page.
    
    Args:
        url: URL to fetch
        timeout: Request timeout in seconds
        
    Returns:
        Extracted text content or None if failed
    """
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        print(f"    🌐 Fetching: {url[:60]}{'...' if len(url) > 60 else ''}")
        logger.info(f"Fetching content from: {url}")
        
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        
        # Handle different content types
        content_type = response.headers.get('content-type', '').lower()
        print(f"    📄 Content type: {content_type.split(';')[0]}")
        
        if 'text/html' in content_type:
            # Parse HTML content
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Extract text
            text = soup.get_text()
            
            # Clean up text
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = '\n'.join(chunk for chunk in chunks if chunk)
            
            print(f"    ✅ Extracted {len(text):,} characters from HTML")
            logger.info(f"Extracted {len(text)} characters from HTML: {url}")
            return text
            
        elif 'application/pdf' in content_type:
            print(f"    ⚠️  PDF content detected, skipping")
            logger.warning(f"PDF content detected at {url}, skipping (would need separate PDF processing)")
            return None
            
        elif 'text/' in content_type:
            # Plain text content
            text = response.text
            print(f"    ✅ Extracted {len(text):,} characters from text")
            logger.info(f"Extracted {len(text)} characters from text: {url}")
            return text
            
        else:
            print(f"    ⚠️  Unsupported content type: {content_type}")
            logger.warning(f"Unsupported content type '{content_type}' for URL: {url}")
            return None
            
    except requests.exceptions.Timeout:
        print(f"    ⏰ Timeout after {timeout}s")
        logger.error(f"Timeout fetching {url}")
        return None
    except requests.exceptions.RequestException as e:
        print(f"    ❌ Request failed: {str(e)[:50]}")
        logger.error(f"Failed to fetch {url}: {e}")
        return None
    except Exception as e:
        print(f"    ❌ Processing error: {str(e)[:50]}")
        logger.error(f"Error processing content from {url}: {e}")
        return None


def fetch_multiple_urls(urls: List[str], delay: float = 1.0, max_retries: int = 2) -> Dict[str, Optional[str]]:
    """
    Fetch content from multiple URLs with rate limiting and retries.
    
    Args:
        urls: List of URLs to fetch
        delay: Delay between requests in seconds
        max_retries: Maximum number of retries per URL
        
    Returns:
        Dictionary mapping URLs to their content (or None if failed)
    """
    results = {}
    successful_count = 0
    
    print(f"\n🌐 Starting to fetch content from {len(urls)} URLs...")
    print(f"⏱️  Rate limit: {delay}s delay between requests")
    print(f"🔄 Max retries per URL: {max_retries}")
    
    for i, url in enumerate(urls):
        print(f"\n📥 [{i+1:2d}/{len(urls)}] Processing URL...")
        logger.info(f"Processing URL {i+1}/{len(urls)}: {url}")
        
        content = None
        for attempt in range(max_retries + 1):
            content = fetch_web_content(url)
            if content is not None:
                successful_count += 1
                break
            elif attempt < max_retries:
                print(f"    🔄 Retry {attempt + 1}/{max_retries} in {delay * 2}s...")
                logger.warning(f"Retry {attempt + 1}/{max_retries} for {url}")
                time.sleep(delay * 2)  # Longer delay on retry
        
        results[url] = content
        
        # Progress summary
        if content:
            print(f"    ✅ Success ({len(content):,} chars)")
        else:
            print(f"    ❌ Failed after {max_retries + 1} attempts")
        
        # Rate limiting
        if i < len(urls) - 1:  # Don't sleep after the last URL
            print(f"    ⏱️  Waiting {delay}s before next request...")
            time.sleep(delay)
    
    print(f"\n📊 URL Fetching Summary:")
    print(f"  ✅ Successful: {successful_count}/{len(urls)} ({successful_count/len(urls)*100:.1f}%)")
    print(f"  ❌ Failed: {len(urls) - successful_count}/{len(urls)}")
    
    return results


def process_pdf_with_web_content(pdf_path: str, output_path: Optional[str] = None, 
                                fetch_urls: bool = True, url_delay: float = 1.0) -> Tuple[str, Dict[str, Optional[str]]]:
    """
    Extract text from PDF and optionally fetch content from URLs found in the PDF.
    
    Args:
        pdf_path: Path to the PDF file
        output_path: Path for the output text file
        fetch_urls: Whether to fetch content from URLs found in the PDF
        url_delay: Delay between URL requests in seconds
        
    Returns:
        Tuple of (combined_text, url_contents_dict)
    """
    print(f"\n🚀 Starting enhanced PDF processing...")
    print(f"📁 Input file: {pdf_path}")
    print(f"🌐 URL fetching: {'Enabled' if fetch_urls else 'Disabled'}")
    
    # Extract text from PDF
    pdf_text = extract_text_from_pdf(pdf_path)
    
    url_contents = {}
    combined_text = pdf_text
    
    if fetch_urls:
        # Extract URLs from PDF text
        urls = extract_urls_from_text(pdf_text)
        logger.info(f"Found {len(urls)} URLs in PDF")
        
        if urls:
            # Fetch content from URLs
            url_contents = fetch_multiple_urls(urls, delay=url_delay)
            
            # Combine PDF text with web content
            print(f"\n🔗 Combining PDF text with web content...")
            web_texts = []
            successful_fetches = 0
            
            for url, content in url_contents.items():
                if content:
                    web_texts.append(f"\n\n--- Content from {url} ---\n{content}")
                    successful_fetches += 1
                    logger.info(f"Added content from {url} ({len(content)} chars)")
            
            if web_texts:
                combined_text = pdf_text + "\n\n=== WEB CONTENT ===" + "".join(web_texts)
                print(f"✅ Combined content from {successful_fetches} successful web fetches")
                print(f"📊 Total combined text: {len(combined_text):,} characters")
                logger.info(f"Combined text length: {len(combined_text)} characters")
            else:
                print("⚠️  No web content was successfully fetched")
        else:
            print("ℹ️  No URLs found in PDF text")
    
    # Save combined text if output path is provided
    if output_path:
        print(f"\n💾 Saving combined text to: {output_path}")
        save_extracted_text(combined_text, output_path)
        print(f"✅ Text saved successfully")
    
    print(f"\n🎉 PDF processing complete!")
    print(f"📈 Final statistics:")
    print(f"  📄 PDF text: {len(pdf_text):,} characters")
    if fetch_urls and url_contents:
        successful_urls = sum(1 for content in url_contents.values() if content is not None)
        total_web_chars = sum(len(content) for content in url_contents.values() if content is not None)
        print(f"  🌐 Web content: {total_web_chars:,} characters from {successful_urls}/{len(url_contents)} URLs")
        print(f"  📊 Combined total: {len(combined_text):,} characters")
    
    return combined_text, url_contents
