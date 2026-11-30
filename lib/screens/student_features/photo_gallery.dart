import 'package:flutter/material.dart';

import '../../theme.dart';
import '../../widgets/feature_ui.dart';

/// Swipeable photo carousel used on hostel details (UC9) and admin review.
class PhotoCarousel extends StatefulWidget {
  final List<String> urls;
  final double height;
  const PhotoCarousel({super.key, required this.urls, this.height = 230});

  @override
  State<PhotoCarousel> createState() => _PhotoCarouselState();
}

class _PhotoCarouselState extends State<PhotoCarousel> {
  int _page = 0;

  @override
  Widget build(BuildContext context) {
    if (widget.urls.isEmpty) {
      return NetworkPhoto(null, height: widget.height, width: double.infinity);
    }
    return SizedBox(
      height: widget.height,
      child: Stack(
        children: [
          PageView.builder(
            itemCount: widget.urls.length,
            onPageChanged: (i) => setState(() => _page = i),
            itemBuilder: (context, i) => GestureDetector(
              onTap: () => Navigator.push(
                context,
                MaterialPageRoute(builder: (_) => FullscreenGallery(urls: widget.urls, initialIndex: i)),
              ),
              child: NetworkPhoto(widget.urls[i], height: widget.height, width: double.infinity, borderRadius: BorderRadius.circular(18)),
            ),
          ),
          Positioned(
            right: 12,
            bottom: 12,
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
              decoration: BoxDecoration(color: Colors.black54, borderRadius: BorderRadius.circular(12)),
              child: Row(mainAxisSize: MainAxisSize.min, children: [
                const Icon(Icons.photo_library_outlined, color: Colors.white, size: 14),
                const SizedBox(width: 4),
                Text('${_page + 1}/${widget.urls.length}', style: const TextStyle(color: Colors.white, fontSize: 12)),
              ]),
            ),
          ),
        ],
      ),
    );
  }
}

/// Fullscreen, zoomable photo viewer.
class FullscreenGallery extends StatefulWidget {
  final List<String> urls;
  final int initialIndex;
  const FullscreenGallery({super.key, required this.urls, this.initialIndex = 0});

  @override
  State<FullscreenGallery> createState() => _FullscreenGalleryState();
}

class _FullscreenGalleryState extends State<FullscreenGallery> {
  late final PageController _controller = PageController(initialPage: widget.initialIndex);
  late int _page = widget.initialIndex;

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        backgroundColor: Colors.black,
        foregroundColor: Colors.white,
        title: Text('${_page + 1} / ${widget.urls.length}'),
      ),
      body: Column(
        children: [
          Expanded(
            child: PageView.builder(
              controller: _controller,
              itemCount: widget.urls.length,
              onPageChanged: (i) => setState(() => _page = i),
              itemBuilder: (context, i) => InteractiveViewer(
                maxScale: 4,
                child: Center(
                  child: Image.network(
                    widget.urls[i],
                    fit: BoxFit.contain,
                    errorBuilder: (context, error, stack) => const Icon(Icons.broken_image_outlined, color: Colors.white54, size: 64),
                  ),
                ),
              ),
            ),
          ),
          SizedBox(
            height: 70,
            child: ListView.builder(
              scrollDirection: Axis.horizontal,
              padding: const EdgeInsets.all(8),
              itemCount: widget.urls.length,
              itemBuilder: (context, i) => GestureDetector(
                onTap: () => _controller.animateToPage(i, duration: const Duration(milliseconds: 250), curve: Curves.easeOut),
                child: Container(
                  margin: const EdgeInsets.only(right: 6),
                  decoration: BoxDecoration(border: Border.all(color: i == _page ? AppTheme.tealMint : Colors.transparent, width: 2), borderRadius: BorderRadius.circular(8)),
                  child: NetworkPhoto(widget.urls[i], width: 70, height: 54, borderRadius: BorderRadius.circular(6)),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
